"""Zone configuration endpoints.

Zones live in the database rather than YAML files so they can be edited
through the API. The bundled `config/zones.yaml` is only a fallback for a
camera that has no zones defined yet.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from apocore.database import get_db
from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import pick_branch, pick_organization
from app.models import Zone
from app.schemas import ZoneCreate, ZoneList, ZoneOut

router = APIRouter(prefix="/zones", tags=["zones"])

VALID_ZONE_TYPES = ("entrance", "checkout", "shelf", "restricted", "general", "custom")


@router.get("", response_model=ZoneList, summary="List zones")
def list_zones(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> ZoneList:
    """Every zone configured for the scope."""
    stmt = (
        select(Zone)
        .where(
            Zone.organization_id == scope.organization_id,
            Zone.branch_id == scope.branch_id,
        )
        .order_by(Zone.zone_id)
    )
    zones = list(db.execute(stmt).scalars())
    return ZoneList(
        data=[ZoneOut.model_validate(zone) for zone in zones],
        count=len(zones),
    )


@router.post("", response_model=ZoneOut, status_code=200, summary="Create or update a zone")
def upsert_zone(
    payload: ZoneCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> ZoneOut:
    """Create a zone, or update it when the zone id already exists."""
    if payload.zone_type not in VALID_ZONE_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"zone_type must be one of {', '.join(VALID_ZONE_TYPES)}",
        )
    if len(payload.polygon) < 3:
        raise HTTPException(status_code=422, detail="A zone polygon needs at least three points")

    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)

    stmt = select(Zone).where(
        Zone.organization_id == organization_id,
        Zone.branch_id == branch_id,
        Zone.zone_id == payload.zone_id,
    )
    zone = db.execute(stmt).scalar_one_or_none()
    if zone is None:
        zone = Zone(
            organization_id=payload.organization_id,
            branch_id=payload.branch_id,
            zone_id=payload.zone_id,
            name=payload.name,
        )
        db.add(zone)
    zone.name = payload.name
    zone.zone_type = payload.zone_type
    zone.polygon = [[float(point[0]), float(point[1])] for point in payload.polygon]
    zone.capacity = payload.capacity
    zone.dwell_threshold = payload.dwell_threshold
    zone.enabled = payload.enabled
    db.commit()
    return ZoneOut.model_validate(zone)


@router.get("/{zone_id}", response_model=ZoneOut, summary="Get one zone")
def get_zone(
    zone_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> ZoneOut:
    stmt = select(Zone).where(
        Zone.organization_id == scope.organization_id,
        Zone.branch_id == scope.branch_id,
        Zone.zone_id == zone_id,
    )
    zone = db.execute(stmt).scalar_one_or_none()
    if zone is None:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id} was not found")
    return ZoneOut.model_validate(zone)


@router.put("/{zone_id}", response_model=ZoneOut, summary="Replace a zone")
def replace_zone(
    zone_id: str,
    payload: ZoneCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> ZoneOut:
    """Replace a zone definition."""
    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)
    stmt = select(Zone).where(
        Zone.organization_id == organization_id,
        Zone.branch_id == branch_id,
        Zone.zone_id == zone_id,
    )
    zone = db.execute(stmt).scalar_one_or_none()
    if zone is None:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id} was not found")
    zone.name = payload.name
    zone.zone_type = payload.zone_type
    zone.polygon = [[float(point[0]), float(point[1])] for point in payload.polygon]
    zone.capacity = payload.capacity
    zone.dwell_threshold = payload.dwell_threshold
    zone.enabled = payload.enabled
    db.commit()
    return ZoneOut.model_validate(zone)


@router.delete("/{zone_id}", status_code=200, summary="Delete a zone")
def delete_zone(
    zone_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> dict:
    """Remove a zone from the scope."""
    stmt = select(Zone).where(
        Zone.organization_id == scope.organization_id,
        Zone.branch_id == scope.branch_id,
        Zone.zone_id == zone_id,
    )
    zone = db.execute(stmt).scalar_one_or_none()
    if zone is None:
        raise HTTPException(status_code=404, detail=f"Zone {zone_id} was not found")
    db.delete(zone)
    db.commit()
    return {"deleted": zone_id}
