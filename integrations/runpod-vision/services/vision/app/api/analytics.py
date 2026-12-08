"""Analytics summary endpoint."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from apocore.database import get_db
from apocore.settings import get_settings
from apocore.tenancy import Scope, resolve_scope

from app.models import Camera, VisionEvent, VisionRun, Zone
from app.schemas import AnalyticsSummary

logger = logging.getLogger("aposira.vision.api")

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary", response_model=AnalyticsSummary, summary="Security summary")
def analytics_summary(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> AnalyticsSummary:
    """A snapshot of the current security picture for the scope.

    Zone occupancy and footfall come from the most recent completed run, so
    they describe the last processing session rather than live state.
    """
    retention_days = get_settings().vision_retention_days
    import time

    cutoff = time.time() - retention_days * 86400

    cameras = db.execute(
        select(func.count()).select_from(Camera).where(
            Camera.organization_id == scope.organization_id,
            Camera.branch_id == scope.branch_id,
        )
    ).scalar_one()
    zones = db.execute(
        select(func.count()).select_from(Zone).where(
            Zone.organization_id == scope.organization_id,
            Zone.branch_id == scope.branch_id,
        )
    ).scalar_one()

    events = db.execute(
        select(VisionEvent).where(
            VisionEvent.organization_id == scope.organization_id,
            VisionEvent.branch_id == scope.branch_id,
            VisionEvent.timestamp >= cutoff,
        )
    ).scalars().all()

    by_type: dict = {}
    by_severity: dict = {}
    unacknowledged = 0
    for event in events:
        payload = event.payload or {}
        alert_type = payload.get("alert_type") or event.alert_type or "unknown"
        by_type[alert_type] = by_type.get(alert_type, 0) + 1
        severity = payload.get("severity") or "unknown"
        by_severity[severity] = by_severity.get(severity, 0) + 1
        if event.acknowledged_at is None:
            unacknowledged += 1

    latest_run = db.execute(
        select(VisionRun)
        .where(
            VisionRun.organization_id == scope.organization_id,
            VisionRun.branch_id == scope.branch_id,
            VisionRun.status == "completed",
        )
        .order_by(VisionRun.updated_at.desc())
    ).scalars().first()

    zone_occupancy: dict = {}
    footfall = 0
    if latest_run is not None:
        summary = latest_run.summary or {}
        zone_occupancy = summary.get("zone_occupancy") or {}
        footfall = summary.get("footfall") or 0

    return AnalyticsSummary(
        organization_id=scope.organization_id,
        branch_id=scope.branch_id,
        cameras=int(cameras),
        zones=int(zones),
        total_events=len(events),
        unacknowledged_events=unacknowledged,
        by_type=by_type,
        by_severity=by_severity,
        zone_occupancy=zone_occupancy,
        footfall=footfall,
    )
