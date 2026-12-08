"""Durable, branch-scoped processing status and diagnostic messages.

Ported from `aposira/vision/src/alerts/run_store.py`. The method surface and
the status vocabulary are unchanged; the storage moved from SQLite to
PostgreSQL through SQLAlchemy.
"""
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import VisionRun, VisionRunError


class RunStore:
    """Tracks processing runs for one organization and branch."""

    def __init__(self, session: Session, organization_id: str, store_id: str):
        self.session = session
        self.scope = (organization_id, store_id)

    def start(self, camera_id: str, source: str) -> str:
        """Open a run and return its id."""
        run_id = str(uuid4())
        now = datetime.now(timezone.utc)
        self.session.add(
            VisionRun(
                id=run_id,
                organization_id=self.scope[0],
                branch_id=self.scope[1],
                camera_id=camera_id,
                source=source,
                status="running",
                started_at=now,
                updated_at=now,
                frame=0,
                total=0,
                summary={},
                error="",
            )
        )
        self.session.flush()
        return run_id

    def update(
        self,
        run_id: str,
        frame: int = 0,
        total: int = 0,
        status: str = "running",
        summary: Optional[Dict[str, Any]] = None,
        error: str = "",
    ) -> None:
        """Record progress or the final state of a run."""
        if status not in ("running", "completed", "failed", "interrupted", "stopped"):
            raise ValueError("Invalid processing status")
        run = self.session.execute(
            select(VisionRun).where(
                VisionRun.id == run_id,
                VisionRun.organization_id == self.scope[0],
                VisionRun.branch_id == self.scope[1],
            )
        ).scalar_one_or_none()
        if run is None:
            return
        run.frame = frame
        run.total = total
        run.status = status
        run.updated_at = datetime.now(timezone.utc)
        run.summary = summary if summary is not None else (run.summary or {})
        run.error = error or ""
        self.session.flush()

    def error(self, run_id: str, stage: str, frame: int, message: str) -> None:
        """Attach a stage-level diagnostic to a run."""
        exists = self.session.execute(
            select(VisionRun.id).where(
                VisionRun.id == run_id,
                VisionRun.organization_id == self.scope[0],
                VisionRun.branch_id == self.scope[1],
            )
        ).scalar_one_or_none()
        if not exists:
            return
        self.session.add(
            VisionRunError(
                run_id=run_id,
                timestamp=datetime.now(timezone.utc),
                stage=str(stage),
                frame=int(frame or 0),
                message=str(message),
            )
        )
        self.session.flush()

    def recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """The most recent runs for this scope."""
        stmt = (
            select(VisionRun)
            .where(
                VisionRun.organization_id == self.scope[0],
                VisionRun.branch_id == self.scope[1],
            )
            .order_by(VisionRun.started_at.desc(), VisionRun.id.desc())
            .limit(max(1, min(int(limit), 500)))
        )
        rows = self.session.execute(stmt).scalars().all()
        return [
            {
                "id": row.id,
                "camera_id": row.camera_id,
                "source": row.source,
                "status": row.status,
                "frame": row.frame,
                "total": row.total,
                "started_at": row.started_at.isoformat() if row.started_at else None,
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                "error": row.error,
            }
            for row in rows
        ]

    def errors(self, run_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """The diagnostics recorded for one run."""
        stmt = (
            select(VisionRunError)
            .join(VisionRun, VisionRun.id == VisionRunError.run_id)
            .where(
                VisionRunError.run_id == run_id,
                VisionRun.organization_id == self.scope[0],
                VisionRun.branch_id == self.scope[1],
            )
            .order_by(VisionRunError.id.desc())
            .limit(max(1, min(int(limit), 1000)))
        )
        rows = self.session.execute(stmt).scalars().all()
        return [
            {
                "timestamp": row.timestamp.isoformat() if row.timestamp else None,
                "stage": row.stage,
                "frame": row.frame,
                "message": row.message,
            }
            for row in rows
        ]
