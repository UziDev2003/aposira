"""Shared pytest fixtures for the commerce service.

The suite runs against a temporary SQLite database so it needs no PostgreSQL,
no network access and no state outside the test run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
for path in (str(SERVICE_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from apocore.database import dispose_engine, get_engine, get_session_factory  # noqa: E402
from apocore.testing import use_temporary_database  # noqa: E402
from app.models import Base  # noqa: E402


@pytest.fixture()
def database_url():
    """A fresh temporary SQLite database with the commerce schema created.

    Function scoped so each test starts from an empty ledger.
    """
    path = use_temporary_database("aposira-commerce-test")
    Base.metadata.create_all(bind=get_engine())
    yield path
    dispose_engine()


@pytest.fixture()
def session(database_url):
    """A session bound to the temporary database, rolled back after each test."""
    db_session = get_session_factory()()
    try:
        yield db_session
    finally:
        db_session.rollback()
        db_session.close()


@pytest.fixture()
def client(database_url):
    """A TestClient with the application lifespan running."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def service(session):
    """The commerce service bound to the test session."""
    from app.service import CommerceService

    return CommerceService(session)


ORG = "my-business"
BRANCH = "main-store"
OTHER_BRANCH = "branch-two"


@pytest.fixture()
def product(client):
    """A registered product with 100 units of opening stock."""
    response = client.post(
        "/api/v1/products",
        json={
            "organization_id": ORG,
            "sku": "SKU-1",
            "name": "Basmati Rice 5kg",
            "price_paisa": 650000,
            "cost_paisa": 520000,
        },
    )
    assert response.status_code == 200, response.text
    movement = client.post(
        "/api/v1/stock/movements",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "sku": "SKU-1",
            "quantity": 100,
            "reason": "opening_balance",
            "reference": "OPEN-001",
        },
    )
    assert movement.status_code == 200, movement.text
    return {"sku": "SKU-1", "name": "Basmati Rice 5kg", "price_paisa": 650000}
