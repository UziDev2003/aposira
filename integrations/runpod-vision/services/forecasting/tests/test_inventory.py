"""Inventory optimisation and report export tests."""
from __future__ import annotations

from tests.conftest import BRANCH, SKU


def test_inventory_recommendation_is_stored(client, seeded_history):
    response = client.post(
        "/api/v1/inventory/recommendations",
        json={"sku": SKU, "store_id": BRANCH, "current_stock": 50, "service_level": 0.95},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["sku"] == SKU
    assert body["eoq"] > 0
    assert body["reorder_point"] > 0
    assert body["status"] in {"Normal", "High", "Critical"}


def test_low_stock_raises_an_alert(client, seeded_history):
    response = client.post(
        "/api/v1/inventory/recommendations",
        json={"sku": SKU, "store_id": BRANCH, "current_stock": 0, "service_level": 0.95},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "Critical"

    alerts = client.get("/api/v1/inventory/alerts")
    assert alerts.status_code == 200
    assert alerts.json()["count"] == 1
    assert alerts.json()["data"][0]["alert_type"] == "low_stock"


def test_inventory_recommendation_without_data_returns_404(client):
    response = client.post(
        "/api/v1/inventory/recommendations",
        json={"sku": "NOPE", "store_id": BRANCH, "current_stock": 10},
    )
    assert response.status_code == 404


def test_abc_analysis(client, seeded_history):
    response = client.get("/api/v1/inventory/abc-analysis")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "summary" in body
    assert len(body["details"]) >= 1


def test_report_export_returns_a_csv(client, seeded_history):
    client.post(
        "/api/v1/forecast/generate",
        json={"sku": SKU, "store_id": BRANCH, "horizon": 7, "model_type": "seasonal_naive"},
    )
    response = client.get(
        "/api/v1/reports/export",
        params={"report_type": "forecast", "format_type": "CSV", "sku": SKU, "store_id": BRANCH},
    )
    assert response.status_code == 200, response.text
    assert "text/csv" in response.headers["content-type"]
    assert "attachment" in response.headers["content-disposition"]
    assert b"forecast_date" in response.content


def test_report_export_without_records_returns_404(client, seeded_history):
    response = client.get(
        "/api/v1/reports/export",
        params={"report_type": "forecast", "format_type": "CSV", "sku": "NOPE", "store_id": BRANCH},
    )
    assert response.status_code == 404
