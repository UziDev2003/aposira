"""SQLAlchemy models for the APOSIRA vision service.

These tables replace the SQLite stores the original vision module used:
`aposira/vision/data/events.sqlite3` (events) and the `vision_runs` /
`vision_run_errors` tables in the same file.

Types are portable so the same models run on PostgreSQL (production) and
SQLite (the unit test suite).
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp used as a column default."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for the vision service."""


class Camera(Base):
    """A camera and the source it watches."""

    __tablename__ = "cameras"
    __table_args__ = (
        UniqueConstraint(
            "organization_id", "branch_id", "camera_id", name="uq_cameras_scope_camera"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[str] = mapped_column(String(128), nullable=False)
    branch_id: Mapped[str] = mapped_column(String(128), nullable=False)
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="video")
    source_url: Mapped[str] = mapped_column(String(1024), default="")
    resolution: Mapped[str] = mapped_column(String(32), default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class Zone(Base):
    """A zone polygon and its thresholds for one camera scope."""

    __tablename__ = "zones"
    __table_args__ = (
        UniqueConstraint(
            "organization_id", "branch_id", "zone_id", name="uq_zones_scope_zone"
        ),
        Index("ix_zones_scope", "organization_id", "branch_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[str] = mapped_column(String(128), nullable=False)
    branch_id: Mapped[str] = mapped_column(String(128), nullable=False)
    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    zone_id: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    zone_type: Mapped[str] = mapped_column(String(64), default="general")
    polygon: Mapped[list] = mapped_column(JSON, default=list)
    capacity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dwell_threshold: Mapped[float] = mapped_column(Float, default=120.0)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class VisionRun(Base):
    """One processing run over a video or RTSP source."""

    __tablename__ = "vision_runs"
    __table_args__ = (
        Index("ix_vision_runs_scope_started", "organization_id", "branch_id", "started_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    organization_id: Mapped[str] = mapped_column(String(128), nullable=False)
    branch_id: Mapped[str] = mapped_column(String(128), nullable=False)
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False)
    source: Mapped[str] = mapped_column(String(1024), default="")
    status: Mapped[str] = mapped_column(String(32), default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
    frame: Mapped[int] = mapped_column(Integer, default=0)
    total: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")


class VisionRunError(Base):
    """A stage-level diagnostic recorded during a run."""

    __tablename__ = "vision_run_errors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    stage: Mapped[str] = mapped_column(String(128), default="")
    frame: Mapped[int] = mapped_column(Integer, default=0)
    message: Mapped[str] = mapped_column(Text, default="")


class VisionEvent(Base):
    """A security event produced by the vision pipeline.

    The full alert record is kept in `payload` so the event shape can evolve
    without a migration, exactly as the original JSON column behaved.
    """

    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_scope_time", "organization_id", "branch_id", "timestamp"),
        Index("ix_events_camera_time", "camera_id", "timestamp"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    organization_id: Mapped[str] = mapped_column(String(128), nullable=False)
    branch_id: Mapped[str] = mapped_column(String(128), nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    alert_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    severity_score: Mapped[int] = mapped_column(Integer, default=0)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    acknowledged_at: Mapped[float | None] = mapped_column(Float, nullable=True)
