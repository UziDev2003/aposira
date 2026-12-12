"""Database helpers specific to the commerce service.

The engine and session plumbing live in `apocore.database`. This module
adds the service-specific pieces: foreign-key enforcement for SQLite (used by
the test suite) and schema creation on boot.
"""
from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from apocore.database import get_engine, get_session_factory
from apocore.settings import get_settings

from app.models import Base

logger = logging.getLogger("aposira.commerce.db")

#: The append-only guard for the stock ledger.
#:
#: The stock ledger must never be updated or deleted: a correction is a new
#: compensating movement. PostgreSQL enforces this with a trigger. The same
#: guard is installed by the Alembic migration, and it is installed here as
#: well so the guarantee holds even when the schema was created by
#: `create_all` instead of the migration.
_APPEND_ONLY_FUNCTION = """
CREATE OR REPLACE FUNCTION aposira_reject_stock_movement_mutation()
RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'The stock ledger is append-only; append a correcting movement';
END;
$$ LANGUAGE plpgsql;
"""

_APPEND_ONLY_TRIGGERS = (
    """
    DROP TRIGGER IF EXISTS no_stock_movement_update ON stock_movements;
    CREATE TRIGGER no_stock_movement_update
    BEFORE UPDATE ON stock_movements
    FOR EACH ROW EXECUTE FUNCTION aposira_reject_stock_movement_mutation();
    """,
    """
    DROP TRIGGER IF EXISTS no_stock_movement_delete ON stock_movements;
    CREATE TRIGGER no_stock_movement_delete
    BEFORE DELETE ON stock_movements
    FOR EACH ROW EXECUTE FUNCTION aposira_reject_stock_movement_mutation();
    """,
)


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, connection_record):
    """SQLite ignores foreign keys unless asked. PostgreSQL does not need this."""
    if type(dbapi_connection).__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def install_immutability_trigger(engine: Optional[Engine] = None) -> bool:
    """Install the append-only guard on the stock ledger.

    Returns True on PostgreSQL, False on any other dialect (SQLite, used by
    the test suite, enforces the rule in the service layer instead).
    """
    engine = engine or get_engine()
    if engine.dialect.name != "postgresql":
        return False
    with engine.begin() as connection:
        connection.execute(text(_APPEND_ONLY_FUNCTION))
        for statement in _APPEND_ONLY_TRIGGERS:
            connection.execute(text(statement))
    logger.info("The stock ledger append-only trigger is installed")
    return True


def create_schema(engine: Optional[Engine] = None) -> None:
    """Create any missing tables.

    A development convenience so a fresh database works without running
    Alembic. Production deployments should run the migrations instead.
    """
    engine = engine or get_engine()
    Base.metadata.create_all(bind=engine)
    install_immutability_trigger(engine)
    logger.info("Commerce schema is up to date")


def drop_schema(engine: Optional[Engine] = None) -> None:
    """Drop every commerce table. Used by tests."""
    engine = engine or get_engine()
    Base.metadata.drop_all(bind=engine)


def get_session() -> Session:
    """Create a standalone session. Prefer the `get_db` dependency in routes."""
    return get_session_factory()()


def schema_ready() -> bool:
    """True when the expected tables exist."""
    from sqlalchemy import inspect

    settings = get_settings()
    engine = get_engine()
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    required = {
        "products",
        "customers",
        "orders",
        "order_items",
        "stock_movements",
        "loyalty",
        "audit",
    }
    return required.issubset(tables)
