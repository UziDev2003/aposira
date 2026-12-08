"""Database helpers specific to the vision service."""
from __future__ import annotations

import logging
from typing import List, Optional

from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from apocore.database import get_engine, get_session_factory
from apocore.settings import get_settings

from app.models import Base, Camera, VisionEvent, VisionRun, Zone

logger = logging.getLogger("aposira.vision.db")


def create_schema(engine=None) -> None:
    """Create any missing tables.

    A development convenience so a fresh database works without running
    Alembic. Production deployments should run the migrations instead.
    """
    engine = engine or get_engine()
    with engine.begin() as connection:
        Base.metadata.create_all(bind=connection)
        if "camera_id" not in {column["name"] for column in inspect(connection).get_columns("zones")}:
            connection.execute(text("ALTER TABLE zones ADD COLUMN camera_id VARCHAR(128)"))
    logger.info("Vision schema is up to date")


def drop_schema(engine=None) -> None:
    """Drop every vision table. Used by tests."""
    engine = engine or get_engine()
    Base.metadata.drop_all(bind=engine)


def get_session() -> Session:
    """Create a standalone session. Prefer the `get_db` dependency in routes."""
    return get_session_factory()()


def list_zones(session: Session, organization_id: str, branch_id: str | None,
               camera_id: str | None = None) -> List[Zone]:
    """Every zone in the scope, ordered by id."""
    stmt = (
        select(Zone)
        .where(
            Zone.organization_id == organization_id,
            Zone.branch_id == branch_id,
        )
        .order_by(Zone.zone_id)
    )
    zones = list(session.execute(stmt).scalars())
    if camera_id is None:
        return zones
    camera_zones = [zone for zone in zones if zone.camera_id == camera_id]
    return camera_zones or [zone for zone in zones if zone.camera_id is None]


def list_cameras(session: Session, organization_id: str, branch_id: str) -> List[Camera]:
    """Every camera in the scope, ordered by id."""
    stmt = (
        select(Camera)
        .where(
            Camera.organization_id == organization_id,
            Camera.branch_id == branch_id,
        )
        .order_by(Camera.camera_id)
    )
    return list(session.execute(stmt).scalars())


def prune_old_events(session: Session, retention_days: Optional[int] = None) -> int:
    """Delete events older than the retention window, across every scope."""
    import time

    if retention_days is None:
        retention_days = get_settings().vision_retention_days
    cutoff = time.time() - retention_days * 86400
    rows = session.execute(
        select(VisionEvent).where(VisionEvent.timestamp < cutoff)
    ).scalars().all()
    for row in rows:
        session.delete(row)
    session.flush()
    return len(rows)


def active_run_for_camera(session: Session, organization_id: str, branch_id: str, camera_id: str) -> Optional[VisionRun]:
    """The running job for a camera, if there is one."""
    stmt = (
        select(VisionRun)
        .where(
            VisionRun.organization_id == organization_id,
            VisionRun.branch_id == branch_id,
            VisionRun.camera_id == camera_id,
            VisionRun.status == "running",
        )
        .order_by(VisionRun.started_at.desc())
    )
    return session.execute(stmt).scalars().first()
