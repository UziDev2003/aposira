"""Stock ledger tests."""
from __future__ import annotations

from tests.conftest import BRANCH, ORG


def _movement(client, **overrides):
    payload = {
        "organization_id": ORG,
        "branch_id": BRANCH,
        "sku": "SKU-1",
        "quantity": 10,
        "reason": "purchase",
        "reference": "REF-1",
    }
    payload.update(overrides)
    return client.post("/api/v1/stock/movements", json=payload)


def test_movement_updates_stock(client, product):
    response = _movement(client)
    assert response.status_code == 200
    assert response.json()["idempotent_replay"] is False

    stock = client.get(
        "/api/v1/stock/SKU-1",
        params={"organization_id": ORG, "branch_id": BRANCH},
    )
    assert stock.status_code == 200
    body = stock.json()
    assert body["on_hand"] == 110
    assert body["reserved"] == 0
    assert body["available"] == 110


def test_movement_is_idempotent_on_reference(client, product):
    first = _movement(client)
    second = _movement(client)
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["idempotent_replay"] is True
    assert first.json()["id"] == second.json()["id"]

    movements = client.get(
        "/api/v1/stock/movements",
        params={"organization_id": ORG, "branch_id": BRANCH, "limit": 50},
    )
    assert movements.json()["count"] == 2  # opening balance plus one movement


def test_movement_reference_conflict(client, product):
    _movement(client, quantity=10)
    conflict = _movement(client, quantity=25)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "conflict"


def test_movement_for_unknown_product(client):
    response = _movement(client, sku="NOPE")
    assert response.status_code == 404


def test_zero_quantity_movement_rejected(client, product):
    response = _movement(client, quantity=0)
    assert response.status_code == 422


def test_movement_requires_reference(client, product):
    response = _movement(client, reference="   ")
    assert response.status_code == 422


def test_movement_below_reserved_stock_is_rejected(client, product):
    checkout = client.post(
        "/api/v1/orders",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "cart": {"SKU-1": 90},
            "source": "online",
            "payment": "cash",
            "reference": "RES-1",
        },
    )
    assert checkout.status_code == 200

    rejected = _movement(client, quantity=-20, reason="adjustment")
    assert rejected.status_code == 409


def test_stock_rows_cover_every_product(client, product):
    rows = client.get(
        "/api/v1/stock", params={"organization_id": ORG, "branch_id": BRANCH}
    )
    assert rows.status_code == 200
    assert rows.json()["count"] >= 1
    entry = next(r for r in rows.json()["data"] if r["sku"] == "SKU-1")
    assert entry["on_hand"] == 100
    assert entry["available"] == 100


def test_branch_isolation(client, product):
    other = client.get(
        "/api/v1/stock/SKU-1",
        params={"organization_id": ORG, "branch_id": "branch-two"},
    )
    assert other.status_code == 200
    assert other.json()["on_hand"] == 0
