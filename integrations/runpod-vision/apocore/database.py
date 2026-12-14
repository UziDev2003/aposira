"""Database engine, session and FastAPI dependency helpers.

The APOSIRA services all persist to PostgreSQL. The helpers here are
dialect-agnostic on purpose: models are written with portable SQLAlchemy
types so the same code runs against PostgreSQL in production and SQLite in
the unit test suite.

Each service owns its own database inside the PostgreSQL server. Point a
service at a different database by setting its own `DATABASE_URL`.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from apocore.settings import Settings, get_settings


def build_engine(settings: Optional[Settings] = None, url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy engine for the configured database."""
    settings = settings or get_settings()
    database_url = make_url(url or settings.service_database_url)
    if database_url.drivername in {"postgres", "postgresql"}:
        database_url = database_url.set(drivername="postgresql+psycopg")
    engine_kwargs = {
        "echo": settings.db_echo,
        "future": True,
        "pool_pre_ping": True,
    }
    # SQLite (used by the test suite) does not accept pool sizing options.
    if database_url.get_backend_name() != "sqlite":
        engine_kwargs.update(
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout,
        )
    connect_args = {}
    if database_url.get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 15
    return create_engine(database_url, connect_args=connect_args, **engine_kwargs)


def build_session_factory(engine: Engine) -> sessionmaker:
    """Create a session factory bound to an engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker] = None


def init_engine(settings: Optional[Settings] = None, url: Optional[str] = None) -> Engine:
    """Create (once) the process-wide engine."""
    global _engine, _session_factory
    if _engine is None:
        _engine = build_engine(settings, url)
        _session_factory = build_session_factory(_engine)
    return _engine


def get_engine() -> Engine:
    """Return the process-wide engine, creating it on first use."""
    return init_engine()


def get_session_factory() -> sessionmaker:
    """Return the process-wide session factory."""
    if _session_factory is None:
        init_engine()
    assert _session_factory is not None
    return _session_factory


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped session.

    The session is rolled back when the request raises, so a failed request
    never leaves a partially applied transaction behind.
    """
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager for use outside a request (scripts, workers, CLI)."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def wait_for_database(
    engine: Optional[Engine] = None,
    attempts: Optional[int] = None,
    delay_seconds: Optional[float] = None,
) -> None:
    """Block until the database accepts connections.

    Container start order is not guaranteed, so every service waits for
    PostgreSQL before accepting traffic instead of crash-looping.
    """
    settings = get_settings()
    engine = engine or get_engine()
    attempts = attempts if attempts is not None else settings.db_wait_attempts
    delay_seconds = delay_seconds if delay_seconds is not None else settings.db_wait_delay_seconds
    last_error: Optional[Exception] = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return
        except Exception as exc:  # pragma: no cover - depends on timing
            last_error = exc
            if attempt == attempts:
                break
            time.sleep(delay_seconds)
    raise RuntimeError(f"Database not reachable after {attempts} attempts: {last_error}")


def database_is_healthy(engine: Optional[Engine] = None) -> bool:
    """Return True when the database answers a trivial query."""
    try:
        engine = engine or get_engine()
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def dispose_engine() -> None:
    """Dispose the engine. Used by tests between database swaps."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
