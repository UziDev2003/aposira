"""Shared pytest fixtures for the forecasting service.

The suite runs against a temporary SQLite database, so it needs no PostgreSQL
and no network access.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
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

ORG = "my-business"
BRANCH = "main-store"
SKU = "SKU-1"


@pytest.fixture()
def database_url():
    """A fresh temporary SQLite database with the forecasting schema created."""
    path = use_temporary_database("aposira-forecasting-test")
    Base.metadata.create_all(bind=get_engine())
    yield path
    dispose_engine()


@pytest.fixture()
def session(database_url):
    """A session bound to the temporary database."""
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
def seeded_history(session):
    """Two hundred consecutive days of sales for one SKU in one store.

    Enough history for the six-month validation the forecaster applies.
    """
    from app.db import get_database
    from app.models import Product, Store

    database = get_database(session)
    session.add(
        Store(store_id=BRANCH, store_name="Main Store", city="Lahore", area="Gulberg")
    )
    session.add(
        Product(
            sku_id=SKU,
            product_name="Basmati Rice 5kg",
            unit_cost=5200.0,
            unit_price=6500.0,
            lead_time_days=5,
        )
    )
    session.flush()

    start = date.today() - timedelta(days=199)
    rows = []
    for offset in range(200):
        rows.append(
            {
                "date": start + timedelta(days=offset),
                "sku": SKU,
                "store_id": BRANCH,
                "sales_qty": 10 + (offset % 7),
                "unit_price": 6500.0,
                "promotion_flag": 0,
            }
        )
    database.save_sales(pd_frame(rows))
    session.commit()
    return {"sku": SKU, "store_id": BRANCH, "days": 200}


def pd_frame(rows):
    """Build a pandas DataFrame from plain dictionaries."""
    import pandas as pd

    return pd.DataFrame(rows)
