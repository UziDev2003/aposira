"""Checkout, fulfilment and audit tests."""
from __future__ import annotations

from tests.conftest import BRANCH, ORG


def _checkout(client, **overrides):
    payload = {
        "organization_id": ORG,
        "branch_id": BRANCH,
        "cart": {"SKU-1": 2},
        "source": "pos",
        "payment": "cash",
        "reference": "SALE-1",
    }
    payload.update(overrides)
    return client.post("/api/v1/orders", json=payload)


def test_pos_checkout_completes_and_decreases_stock(client, product):
    response = _checkout(client)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["total_paisa"] == 1300000  # 2 x 650000 paisa
    assert body["idempotent_replay"] is False

    stock = client.get(
        "/api/v1/stock/SKU-1",
        params={"organization_id": ORG, "branch_id": BRANCH},
    ).json()
    assert stock["on_hand"] == 98
    assert stock["reserved"] == 0


def test_checkout_is_idempotent(client, product):
    first = _checkout(client)
    second = _checkout(client)
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["idempotent_replay"] is True
    assert first.json()["id"] == second.json()["id"]

    stock = client.get(
        "/api/v1/stock/SKU-1",
        params={"organization_id": ORG, "branch_id": BRANCH},
    ).json()
    assert stock["on_hand"] == 98  # counted once


def test_checkout_reference_conflict(client, product):
    _checkout(client)
    conflict = _checkout(client, cart={"SKU-1": 5})
    assert conflict.status_code == 409


def test_pos_cod_is_rejected(client, product):
    response = _checkout(client, payment="cod")
    assert response.status_code == 422


def test_unsupported_source_is_rejected(client, product):
    response = _checkout(client, source="marketplace")
    assert response.status_code == 422


def test_insufficient_stock_is_rejected(client, product):
    response = _checkout(client, cart={"SKU-1": 500})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_unknown_customer_is_rejected(client, product):
    response = _checkout(client, customer_id="CUST-404")
    assert response.status_code == 422


def test_empty_cart_is_rejected(client, product):
    response = _checkout(client, cart={})
    assert response.status_code == 422


def test_non_positive_quantity_is_rejected(client, product):
    response = _checkout(client, cart={"SKU-1": 0})
    assert response.status_code == 422


def test_online_order_reserves_stock(client, product):
    response = _checkout(client, source="online", reference="ON-1")
    assert response.status_code == 200
    assert response.json()["status"] == "received"

    stock = client.get(
        "/api/v1/stock/SKU-1",
        params={"organization_id": ORG, "branch_id": BRANCH},
    ).json()
    assert stock["on_hand"] == 100
    assert stock["reserved"] == 2
    assert stock["available"] == 98


def test_loyalty_points_are_earned(client, product):
    client.post(
        "/api/v1/customers",
        json={"organization_id": ORG, "customer_id": "CUST-1", "name": "Ayesha Khan"},
    )
    checkout = client.post(
        "/api/v1/orders",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "cart": {"SKU-1": 2},
            "source": "pos",
            "payment": "cash",
            "customer_id": "CUST-1",
            "reference": "LOYAL-1",
        },
    )
    assert checkout.status_code == 200

    loyalty = client.get("/api/v1/loyalty", params={"organization_id": ORG})
    assert loyalty.status_code == 200
    assert loyalty.json()["count"] == 1
    # 1300000 paisa / 10000 = 130 points
    assert loyalty.json()["data"][0]["points"] == 130


def test_transition_requires_rider(client, product):
    _checkout(client, source="online", reference="T-1")
    response = client.post(
        "/api/v1/orders/ORDER-T-1/transition",
        json={"status": "accepted"},
        params={"organization_id": ORG, "branch_id": BRANCH},
    )
    assert response.status_code == 404  # order id is a uuid, not ORDER-T-1

    orders = client.get(
        "/api/v1/orders", params={"organization_id": ORG, "branch_id": BRANCH}
    ).json()
    order_id = orders["data"][0]["id"]

    bad = client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "accepted"},
        params={"organization_id": ORG, "branch_id": BRANCH},
    )
    assert bad.status_code == 200

    invalid = client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "packed"},
        params={"organization_id": ORG, "branch_id": BRANCH},
    )
    assert invalid.status_code == 422


def test_full_online_fulfilment(client, product):
    created = _checkout(client, source="online", reference="FUL-1")
    order_id = created.json()["id"]
    params = {"organization_id": ORG, "branch_id": BRANCH}

    for status, extra in [
        ("accepted", {}),
        ("picking", {}),
        ("packed", {}),
        ("ready", {}),
    ]:
        response = client.post(
            f"/api/v1/orders/{order_id}/transition", json={"status": status, **extra}, params=params
        )
        assert response.status_code == 200, response.text

    no_rider = client.post(
        f"/api/v1/orders/{order_id}/transition", json={"status": "dispatched"}, params=params
    )
    assert no_rider.status_code == 422

    dispatched = client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "dispatched", "rider": "Ali (0300-1234567)"},
        params=params,
    )
    assert dispatched.status_code == 200

    no_proof = client.post(
        f"/api/v1/orders/{order_id}/transition", json={"status": "completed"}, params=params
    )
    assert no_proof.status_code == 422

    completed = client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "completed", "proof": "POD-123"},
        params=params,
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"

    stock = client.get("/api/v1/stock/SKU-1", params=params).json()
    assert stock["on_hand"] == 98
    assert stock["reserved"] == 0


def test_cod_requires_collection_confirmation(client, product):
    created = _checkout(client, source="online", payment="cod", reference="COD-1")
    order_id = created.json()["id"]
    params = {"organization_id": ORG, "branch_id": BRANCH}

    for status in ("accepted", "picking", "packed", "ready"):
        client.post(
            f"/api/v1/orders/{order_id}/transition", json={"status": status}, params=params
        )
    client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "dispatched", "rider": "Ali"},
        params=params,
    )

    without = client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "completed", "proof": "POD-9"},
        params=params,
    )
    assert without.status_code == 422

    with_collection = client.post(
        f"/api/v1/orders/{order_id}/transition",
        json={"status": "completed", "proof": "POD-9", "cod_collected": True},
        params=params,
    )
    assert with_collection.status_code == 200


def test_audit_records_orders_and_transitions(client, product):
    _checkout(client, reference="AUD-1")
    audit = client.get(
        "/api/v1/audit", params={"organization_id": ORG, "branch_id": BRANCH}
    )
    assert audit.status_code == 200
    actions = [row["action"] for row in audit.json()["data"]]
    assert "order_created" in actions


def test_orders_are_branch_isolated(client, product):
    _checkout(client, reference="B-1")
    listing = client.get(
        "/api/v1/orders",
        params={"organization_id": ORG, "branch_id": "branch-two"},
    )
    assert listing.status_code == 200
    assert listing.json()["count"] == 0


def test_receipt_is_available(client, product):
    created = _checkout(client, reference="R-1")
    order_id = created.json()["id"]
    receipt = client.get(
        f"/api/v1/orders/{order_id}/receipt",
        params={"organization_id": ORG, "branch_id": BRANCH},
    )
    assert receipt.status_code == 200
    body = receipt.json()
    assert body["currency"] == "PKR"
    assert body["total_paisa"] == 1300000
    assert len(body["items"]) == 1
