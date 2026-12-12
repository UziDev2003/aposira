"""Sales data ingestion and retrieval tests."""
from __future__ import annotations

from datetime import date, timedelta

from tests.conftest import BRANCH, ORG, SKU


def _csv(rows: str) -> bytes:
    return rows.encode("utf-8")


def _history_csv(sku: str = "SKU-1", store_id: str = "main-store", days: int = 200) -> bytes:
    """A CSV with consecutive daily sales.

    The validator requires at least six months of history, so a single-row
    upload is rejected. That rule is inherited from the original service and
    is not lowered here.
    """
    start = date.today() - timedelta(days=days - 1)
    lines = ["date,sku,store_id,sales_qty,unit_price,promotion_flag"]
    for offset in range(days):
        day = start + timedelta(days=offset)
        lines.append(f"{day.isoformat()},{sku},{store_id},5,6500,0")
    return _csv("\n".join(lines) + "\n")


def test_upload_rejects_missing_columns(client):
    response = client.post(
        "/api/v1/data/upload/sales",
        files={"file": ("bad.csv", _csv("date,sku\n2024-01-01,SKU-1\n"), "text/csv")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_error"


def test_upload_accepts_history_shorter_than_six_months_with_a_warning(client):
    """Ingestion stores what it is given; only forecasting demands six months.

    A store accumulates history one day at a time, so a short upload is
    stored and reported as a warning. The six-month rule still applies when
    a forecast is requested.
    """
    short = _csv(
        "date,sku,store_id,sales_qty,unit_price,promotion_flag\n"
        "2024-01-01,SKU-1,main-store,5,6500,0\n"
    )
    response = client.post(
        "/api/v1/data/upload/sales",
        files={"file": ("sales.csv", short, "text/csv")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rows"] == 1
    assert any("56" in warning for warning in body["warnings"])


def test_a_short_history_cannot_be_forecast(client, session):
    """Insufficient history is rejected at forecast time."""
    from app.db import get_database
    from app.models import Product, Store

    session.add(Store(store_id="short-store", store_name="Short"))
    session.add(
        Product(sku_id="SHORT-1", product_name="Short", unit_cost=10.0, unit_price=20.0)
    )
    session.flush()

    import pandas as pd

    rows = [
        {
            "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
            "sku": "SHORT-1",
            "store_id": "short-store",
            "sales_qty": 3,
            "unit_price": 20.0,
            "promotion_flag": 0,
        }
        for offset in range(10)
    ]
    get_database(session).save_sales(pd.DataFrame(rows))
    session.commit()

    response = client.post(
        "/api/v1/forecast/generate",
        json={
            "sku": "SHORT-1",
            "store_id": "short-store",
            "horizon": 7,
            "model_type": "seasonal_naive",
        },
    )
    assert response.status_code == 400
    assert "56" in response.json()["error"]["message"].lower()


def test_upload_rejects_unsupported_format(client):
    response = client.post(
        "/api/v1/data/upload/sales",
        files={"file": ("data.txt", _csv("anything"), "text/plain")},
    )
    assert response.status_code == 400


def test_upload_accepts_valid_file(client):
    response = client.post(
        "/api/v1/data/upload/sales",
        files={"file": ("sales.csv", _history_csv(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rows"] == 200
    assert "quality_report" in body


def test_sample_loader_reports_missing_optional_files(client, monkeypatch, tmp_path):
    monkeypatch.setattr("app.db.SAMPLE_DATA_DIR", tmp_path)
    response = client.get("/api/v1/data/load-sample")
    assert response.status_code == 404
    assert "Upload sales history or sync Commerce" in response.json()["error"]["message"]


def test_sales_listing_and_filters(client, seeded_history):
    response = client.get("/api/v1/data/sales", params={"sku": SKU})
    assert response.status_code == 200
    assert response.json()["count"] == 200

    filtered = client.get(
        "/api/v1/data/sales", params={"sku": SKU, "store_id": "other-store"}
    )
    assert filtered.json()["count"] == 0


def test_products_and_stores_listing(client, seeded_history):
    products = client.get("/api/v1/data/products")
    assert products.status_code == 200
    assert products.json()["count"] == 1
    assert products.json()["data"][0]["sku_id"] == SKU

    stores = client.get("/api/v1/data/stores")
    assert stores.status_code == 200
    assert stores.json()["data"][0]["store_id"] == BRANCH


def test_sync_pulls_from_the_commerce_service(client, seeded_history):
    """The commerce client is replaced with a stub that returns POS sales."""
    import pandas as pd

    from app.commerce_client import CommerceClient
    from app.main import app

    class StubClient:
        def __init__(self):
            self.calls = []

        def fetch_sales(self, organization_id, branch_id):
            self.calls.append((organization_id, branch_id))
            import pandas as pd

            start = date.today() - timedelta(days=199)
            rows = []
            for offset in range(200):
                day = start + timedelta(days=offset)
                rows.append(
                    {
                        "date": day.isoformat(),
                        "sku": "SKU-SYNC",
                        "store_id": branch_id,
                        "sales_qty": 4,
                        "unit_price": 100.0,
                        "promotion_flag": 0,
                    }
                )
            return pd.DataFrame(rows)

    stub = StubClient()
    app.dependency_overrides[CommerceClient] = lambda: stub
    try:
        response = client.post(
            "/api/v1/data/sync",
            json={"organization_id": ORG, "branch_id": BRANCH},
        )
    finally:
        app.dependency_overrides.pop(CommerceClient, None)

    assert response.status_code == 200, response.text
    assert response.json()["inserted"] == 200
    assert response.json()["source"] == "commerce-api"
    assert stub.calls == [(ORG, BRANCH)]
    # The stub provides six months of history, so there is nothing to warn about.
    assert response.json()["warnings"] == []


def test_sync_rejects_a_structurally_invalid_feed(client, seeded_history):
    """A feed with missing columns is still rejected."""
    import pandas as pd

    from app.commerce_client import CommerceClient
    from app.main import app

    class BrokenClient:
        def fetch_sales(self, organization_id, branch_id):
            return pd.DataFrame([{"date": "2024-01-01", "sku": "X"}])

    app.dependency_overrides[CommerceClient] = lambda: BrokenClient()
    try:
        response = client.post(
            "/api/v1/data/sync",
            json={"organization_id": ORG, "branch_id": BRANCH},
        )
    finally:
        app.dependency_overrides.pop(CommerceClient, None)

    assert response.status_code == 400


def test_sync_reports_an_unreachable_commerce_service(client, seeded_history):
    """A commerce service that is down produces a clear 502, not a silent success."""
    from app.commerce_client import CommerceClient
    from app.main import app

    class BrokenClient:
        def fetch_sales(self, organization_id, branch_id):
            from app.commerce_client import CommerceServiceError

            raise CommerceServiceError("Could not reach the commerce service")

    app.dependency_overrides[CommerceClient] = lambda: BrokenClient()
    try:
        response = client.post(
            "/api/v1/data/sync",
            json={"organization_id": ORG, "branch_id": BRANCH},
        )
    finally:
        app.dependency_overrides.pop(CommerceClient, None)

    assert response.status_code == 502


def test_replayed_daily_ingestion_updates_without_double_counting(client):
    frame = "date,sku,store_id,sales_qty,unit_price,promotion_flag\n2026-01-01,REPLAY,store,3,10,0\n"
    for body in [frame, frame, frame.replace(",3,10,", ",7,10,")]:
        result = client.post("/api/v1/data/upload/sales", files={"file": ("sales.csv", body.encode(), "text/csv")})
        assert result.status_code == 200, result.text
    rows = client.get("/api/v1/data/sales", params={"sku": "REPLAY", "store_id": "store"}).json()
    assert rows["count"] == 1
    assert rows["data"][0]["sales_qty"] == 7


def test_existing_daily_duplicates_keep_the_latest_snapshot(tmp_path):
    from sqlalchemy import create_engine, text
    from app.db import ensure_daily_sales_index
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE sales (id INTEGER PRIMARY KEY, store_id TEXT, sku TEXT, date TEXT, sales_qty INTEGER)"))
            connection.execute(text("INSERT INTO sales VALUES (1,'s','A','2026-01-01',2),(2,'s','A','2026-01-01',5),(3,'s','B','2026-01-01',4)"))
            ensure_daily_sales_index(connection)
            ensure_daily_sales_index(connection)
            assert connection.execute(text("SELECT sales_qty FROM sales ORDER BY id")).scalars().all() == [5, 4]
    finally:
        engine.dispose()
