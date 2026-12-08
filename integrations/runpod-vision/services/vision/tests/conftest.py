"""Shared pytest fixtures for the vision service.

The suite runs against a temporary SQLite database. Tests that need OpenCV,
ultralytics, MediaPipe or torch skip cleanly rather than failing.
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

ORG = "my-business"
BRANCH = "main-store"
CAMERA_ID = "CAM-01"


@pytest.fixture()
def database_url():
    """A fresh temporary SQLite database with the vision schema created."""
    path = use_temporary_database("aposira-vision-test")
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
def event_store(session):
    """An event store bound to the test session."""
    from app.pipeline.alerts.event_store import EventStore

    return EventStore(session, ORG, BRANCH, retention_days=30)


@pytest.fixture()
def run_store(session):
    """A run store bound to the test session."""
    from app.pipeline.alerts.run_store import RunStore

    return RunStore(session, ORG, BRANCH)
