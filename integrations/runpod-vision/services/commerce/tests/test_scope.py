"""Scope resolution tests.

Every record is scoped by organization and branch. The scope may be supplied
in the request body, as a query parameter, or as a header. These tests cover
all three routes and the conflict case.
"""
from __future__ import annotations

from tests.conftest import BRANCH, ORG


def test_scope_can_come_from_the_body(client):
    created = client.post(
        "/api/v1/products",
        json={
            "organization_id": ORG,
            "sku": "SCOPE-1",
            "name": "Body scoped",
            "price_paisa": 100,
            "cost_paisa": 80,
        },
    )
    assert created.status_code == 200
    assert created.json()["organization_id"] == ORG


def test_scope_can_come_from_the_query_string(client):
    created = client.post(
        "/api/v1/products",
        params={"organization_id": ORG},
        json={"sku": "SCOPE-2", "name": "Query scoped", "price_paisa": 100, "cost_paisa": 80},
    )
    assert created.status_code == 200
    assert created.json()["organization_id"] == ORG


def test_scope_can_come_from_the_headers(client):
    created = client.post(
        "/api/v1/products",
        headers={"X-Organization-Id": ORG},
        json={"sku": "SCOPE-3", "name": "Header scoped", "price_paisa": 100, "cost_paisa": 80},
    )
    assert created.status_code == 200
    assert created.json()["organization_id"] == ORG


def test_a_mismatched_scope_is_rejected(client):
    response = client.post(
        "/api/v1/products",
        params={"organization_id": "other-org"},
        json={
            "organization_id": ORG,
            "sku": "SCOPE-4",
            "name": "Conflicting",
            "price_paisa": 100,
            "cost_paisa": 80,
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_a_missing_scope_is_rejected(client):
    response = client.post(
        "/api/v1/products",
        json={"sku": "SCOPE-5", "name": "No scope", "price_paisa": 100, "cost_paisa": 80},
    )
    assert response.status_code == 422


def test_a_write_with_no_branch_is_rejected(client):
    response = client.post(
        "/api/v1/stock/movements",
        json={
            "organization_id": ORG,
            "sku": "SCOPE-6",
            "quantity": 5,
            "reason": "purchase",
            "reference": "SCOPE-REF-6",
        },
    )
    assert response.status_code == 422


def test_the_transition_endpoint_accepts_the_scope_in_the_body(client):
    """The transition endpoint resolves the scope the same way as the others."""
    client.post(
        "/api/v1/products",
        json={
            "organization_id": ORG,
            "sku": "SCOPE-7",
            "name": "Transition scoped",
            "price_paisa": 100,
            "cost_paisa": 80,
        },
    )
    client.post(
        "/api/v1/stock/movements",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "sku": "SCOPE-7",
            "quantity": 10,
            "reason": "opening_balance",
            "reference": "SCOPE-REF-7",
        },
    )
    created = client.post(
        "/api/v1/orders",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "cart": {"SCOPE-7": 1},
            "source": "online",
            "payment": "cash",
            "reference": "SCOPE-ORDER-7",
        },
    )
    assert created.status_code == 200

    transitioned = client.post(
        f"/api/v1/orders/{created.json()['id']}/transition",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "status": "accepted",
        },
    )
    assert transitioned.status_code == 200, transitioned.text
    assert transitioned.json()["status"] == "accepted"
