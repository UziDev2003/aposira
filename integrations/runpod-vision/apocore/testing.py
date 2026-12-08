"""Helpers for exercising a service against a temporary database.

The production database is PostgreSQL. The unit tests run the same models and
the same service code against a temporary SQLite file, which keeps the test
suite fast and free of external state.

Use the models' portable types (no Postgres-only column types) so both
engines stay compatible.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from apocore.database import dispose_engine, get_session_factory, init_engine


def use_temporary_database(prefix: str = "aposira-test") -> str:
    """Point the process at a fresh temporary SQLite database.

    Returns the path of the database file so a test can assert on it.
    """
    directory = Path(tempfile.mkdtemp(prefix=prefix))
    path = directory / "service.db"
    dispose_engine()
    init_engine(url=f"sqlite+pysqlite:///{path.as_posix()}")
    return str(path)


def reset_database() -> None:
    """Drop the cached engine and session factory."""
    dispose_engine()


def session_factory():
    """Return the active session factory."""
    return get_session_factory()
