"""Security event and alert endpoints."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from apocore.database import get_db
from apocore.settings import get_settings
from apocore.tenancy import Scope, resolve_scope

from app.pipeline.alerts.event_store import EventStore
from app.schemas import EventList

logger = logging.getLogger("aposira.vision.api")

router = APIRouter(prefix="/events", tags=["events"])


@router.get("", response_model=EventList, summary="Search the security event timeline")
def list_events(
    scope: Scope = Depends(resolve_scope),
    since: Optional[float] = Query(default=None, description="Unix timestamp"),
    until: Optional[float] = Query(default=None, description="Unix timestamp"),
    camera_id: Optional[str] = Query(default=None),
    alert_type: Optional[str] = Query(default=None),
    min_severity: int = Query(default=0, ge=0, le=4),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
    include_acknowledged: bool = Query(default=True),
    search: str = Query(default="", description="Free text over the message and zone"),
    limit: int = Query(default=1000, ge=1, le=10000),
    db: Session = Depends(get_db),
) -> EventList:
    """The scoped 30-day event timeline.

    Events are observations for human review, not conclusions.
    """
    store = EventStore(
        db,
        scope.organization_id,
        scope.branch_id,
        retention_days=get_settings().vision_retention_days,
    )
    rows = store.query(
        since=since,
        until=until,
        camera_id=camera_id,
        alert_type=alert_type,
        min_severity=min_severity,
        min_confidence=min_confidence,
        include_acknowledged=include_acknowledged,
        search=search,
        limit=limit,
    )
    return EventList(data=rows, count=len(rows))


@router.post("/{event_id}/acknowledge", summary="Acknowledge an event")
def acknowledge_event(
    event_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> dict:
    """Mark an event as acknowledged.

    The acknowledgement is durable: it is stored on the event and returned by
    the timeline query.
    """
    store = EventStore(
        db,
        scope.organization_id,
        scope.branch_id,
        retention_days=get_settings().vision_retention_days,
    )
    if not store.acknowledge(event_id):
        raise HTTPException(status_code=404, detail=f"Event {event_id} was not found")
    db.commit()
    return {"event_id": event_id, "acknowledged": True}
