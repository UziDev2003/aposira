"""Product catalog tests."""
from __future__ import annotations

from tests.conftest import BRANCH, ORG


def test_upsert_creates_then_updates(client):
    payload = {
        "organization_id": ORG,
        "sku": "SKU-9",
        "name": "Cooking Oil 1L",
        "price_paisa": 55000,
        "cost_paisa": 48000,
    }
    created = client.post("/api/v1/products", json=payload)
    assert created.status_code == 200
    assert created.json()["price_paisa"] == 55000

    payload["name"] = "Cooking Oil 1L (updated)"
    payload["price_paisa"] = 56000
    updated = client.post("/api/v1/products", json=payload)
    assert updated.status_code == 200
    assert updated.json()["name"] == "Cooking Oil 1L (updated)"
    assert updated.json()["price_paisa"] == 56000

    listing = client.get("/api/v1/products", params={"organization_id": ORG})
    assert listing.status_code == 200
    assert listing.json()["count"] == 1


def test_get_product_not_found(client):
    response = client.get(
        "/api/v1/products/MISSING", params={"organization_id": ORG}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_product_requires_organization(client):
    response = client.get("/api/v1/products")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_negative_price_rejected(client):
    response = client.post(
        "/api/v1/products",
        json={
            "organization_id": ORG,
            "sku": "SKU-BAD",
            "name": "Bad",
            "price_paisa": -1,
            "cost_paisa": 0,
        },
    )
    assert response.status_code == 422


def test_products_are_scoped_per_organization(client):
    client.post(
        "/api/v1/products",
        json={
            "organization_id": "other-org",
            "sku": "SKU-X",
            "name": "Other",
            "price_paisa": 100,
            "cost_paisa": 50,
        },
    )
    listing = client.get("/api/v1/products", params={"organization_id": ORG})
    skus = {row["sku"] for row in listing.json()["data"]}
    assert "SKU-X" not in skus
