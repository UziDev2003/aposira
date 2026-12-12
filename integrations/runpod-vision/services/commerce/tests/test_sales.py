"""The sales feed consumed by the forecasting service."""
from __future__ import annotations

from tests.conftest import BRANCH, ORG


def test_sales_feed_shape(client, product):
    client.post(
        "/api/v1/orders",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "cart": {"SKU-1": 3},
            "source": "pos",
            "payment": "cash",
            "reference": "FEED-1",
        },
    )
    response = client.get(
        "/api/v1/sales", params={"organization_id": ORG, "branch_id": BRANCH}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    row = body["data"][0]
    assert set(row.keys()) == {
        "date",
        "sku",
        "store_id",
        "sales_qty",
        "unit_price",
        "promotion_flag",
    }
    assert row["sku"] == "SKU-1"
    assert row["store_id"] == BRANCH
    assert row["sales_qty"] == 3
    assert row["unit_price"] == 6500.0  # 650000 paisa in rupees
    assert row["promotion_flag"] == 0
    assert len(row["date"]) == 10  # YYYY-MM-DD


def test_sales_exclude_unfinished_orders(client, product):
    client.post(
        "/api/v1/orders",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "cart": {"SKU-1": 1},
            "source": "online",
            "payment": "cash",
            "reference": "FEED-2",
        },
    )
    response = client.get(
        "/api/v1/sales", params={"organization_id": ORG, "branch_id": BRANCH}
    )
    assert response.json()["count"] == 0
