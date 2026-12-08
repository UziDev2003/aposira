"""Scoped, searchable 30-day event timeline with durable acknowledgements.

Ported from `aposira/vision/src/alerts/event_store.py`. The behaviour is
unchanged - the same scope, the same filters, the same JSON payload round
trip and the same 30-day retention - but the storage moved from SQLite to
PostgreSQL through SQLAlchemy.

The caller owns a general-purpose store's transaction. A run-owned store
commits each new event so the live API can publish it immediately.
"""
import time
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import VisionEvent


class EventStore:
    """Persists and queries security events for one organization and branch."""

    def __init__(
        self,
        session: Session,
        organization_id: str = "local",
        store_id: str = "main-store",
        retention_days: int = 30,
        run_id: str | None = None,
    ):
        self.session = session
        self.organization_id = organization_id
        self.store_id = store_id
        self.retention_days = retention_days
        self.run_id = run_id
        self.sequence = 0

    def prune(self) -> int:
        """Delete events older than the retention window for this scope."""
        cutoff = time.time() - self.retention_days * 86400
        result = self.session.execute(
            delete(VisionEvent).where(
                VisionEvent.organization_id == self.organization_id,
                VisionEvent.branch_id == self.store_id,
                VisionEvent.timestamp < cutoff,
            )
        )
        return int(result.rowcount or 0)

    def save(self, event: Dict[str, Any]) -> None:
        """Store one event."""
        event = dict(event)
        if self.run_id:
            self.sequence += 1
            event.update(run_id=self.run_id, sequence=self.sequence)
        self.session.add(
            VisionEvent(
                id=str(event["alert_id"]),
                organization_id=self.organization_id,
                branch_id=self.store_id,
                timestamp=float(event["timestamp"]),
                camera_id=event.get("camera_id"),
                alert_type=event.get("alert_type"),
                severity_score=int(event.get("severity_score") or 0),
                payload=dict(event),
            )
        )
        self.session.flush()
        if self.run_id:
            self.session.commit()

    def query(
        self,
        since: Optional[float] = None,
        until: Optional[float] = None,
        camera_id: Optional[str] = None,
        alert_type: Optional[str] = None,
        min_severity: int = 0,
        min_confidence: float = 0.0,
        include_acknowledged: bool = True,
        search: str = "",
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Return the events matching the filters, newest first."""
        floor = max(since or 0, time.time() - self.retention_days * 86400)
        stmt = select(VisionEvent).where(
            VisionEvent.organization_id == self.organization_id,
            VisionEvent.branch_id == self.store_id,
            VisionEvent.timestamp >= floor,
        )
        if until is not None:
            stmt = stmt.where(VisionEvent.timestamp <= until)
        if camera_id:
            stmt = stmt.where(VisionEvent.camera_id == camera_id)
        if alert_type:
            stmt = stmt.where(VisionEvent.alert_type == alert_type)
        stmt = stmt.where(VisionEvent.severity_score >= min_severity)
        if not include_acknowledged:
            stmt = stmt.where(VisionEvent.acknowledged_at.is_(None))
        stmt = stmt.order_by(VisionEvent.timestamp.desc())

        results: List[Dict[str, Any]] = []
        max_rows = max(1, min(int(limit), 10000))
        for row in self.session.execute(stmt).scalars():
            event = dict(row.payload or {})
            if event.get("confidence", 0) < min_confidence:
                continue
            if search and search.casefold() not in (
                (event.get("message") or "") + " " + (event.get("zone_id") or "")
            ).casefold():
                continue
            event["acknowledged_at"] = row.acknowledged_at
            results.append(event)
            if len(results) >= max_rows:
                break
        return results

    def acknowledge(self, event_id: str) -> bool:
        """Mark an event acknowledged. Returns True when a row was updated."""
        row = self.session.execute(
            select(VisionEvent).where(
                VisionEvent.id == event_id,
                VisionEvent.organization_id == self.organization_id,
                VisionEvent.branch_id == self.store_id,
            )
        ).scalar_one_or_none()
        if row is None:
            return False
        if row.acknowledged_at is None:
            row.acknowledged_at = time.time()
            self.session.flush()
        return True
