"""Forecast generation and storage tests."""
from __future__ import annotations

from tests.conftest import BRANCH, SKU


def test_forecast_generate_and_store(client, seeded_history):
    response = client.post(
        "/api/v1/forecast/generate",
        json={
            "sku": SKU,
            "store_id": BRANCH,
            "horizon": 7,
            "model_type": "seasonal_naive",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["message"] == "Forecast generated successfully"
    assert len(body["forecast"]) == 7
    assert set(body["metrics"]) == {"mae", "rmse", "mape"}
    assert body["details"]["model"] == "seasonal_naive"

    results = client.get(
        "/api/v1/forecast/results", params={"sku": SKU, "store_id": BRANCH}
    )
    assert results.status_code == 200
    assert results.json()["count"] == 7


def test_forecast_without_data_returns_404(client):
    response = client.post(
        "/api/v1/forecast/generate",
        json={"sku": "NOPE", "store_id": BRANCH, "horizon": 7, "model_type": "seasonal_naive"},
    )
    assert response.status_code == 404


def test_forecast_rejects_an_unsupported_horizon(client, seeded_history):
    response = client.post(
        "/api/v1/forecast/generate",
        json={"sku": SKU, "store_id": BRANCH, "horizon": 3, "model_type": "seasonal_naive"},
    )
    assert response.status_code == 422


def test_forecast_results_without_a_stored_forecast_returns_404(client, seeded_history):
    response = client.get(
        "/api/v1/forecast/results", params={"sku": SKU, "store_id": "nowhere"}
    )
    assert response.status_code == 404


def test_forecast_rejects_history_with_gaps(client, session):
    """Missing days are not silently converted to zero sales."""
    import pandas as pd

    from app.db import get_database
    from app.models import Product, Store

    session.add(Store(store_id="gap-store", store_name="Gap Store"))
    session.add(Product(sku_id="GAP-1", product_name="Gap", unit_cost=10.0, unit_price=20.0))
    session.flush()

    rows = []
    for offset in (0, 1, 5, 9):
        rows.append(
            {
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=offset),
                "sku": "GAP-1",
                "store_id": "gap-store",
                "sales_qty": 3,
                "unit_price": 20.0,
                "promotion_flag": 0,
            }
        )
    get_database(session).save_sales(pd.DataFrame(rows))
    session.commit()

    response = client.post(
        "/api/v1/forecast/generate",
        json={
            "sku": "GAP-1",
            "store_id": "gap-store",
            "horizon": 7,
            "model_type": "seasonal_naive",
        },
    )
    assert response.status_code == 400
    assert "gap" in response.json()["error"]["message"].lower()
