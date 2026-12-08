"""Camera configuration endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from apocore.database import get_db
from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import pick_branch, pick_organization
from app.models import Camera
from app.schemas import CameraCreate, CameraList, CameraOut

router = APIRouter(prefix="/cameras", tags=["cameras"])


@router.get("", response_model=CameraList, summary="List cameras")
def list_cameras(
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> CameraList:
    """Every camera configured for the scope."""
    stmt = (
        select(Camera)
        .where(
            Camera.organization_id == scope.organization_id,
            Camera.branch_id == scope.branch_id,
        )
        .order_by(Camera.camera_id)
    )
    cameras = list(db.execute(stmt).scalars())
    return CameraList(
        data=[CameraOut.model_validate(camera) for camera in cameras],
        count=len(cameras),
    )


@router.post("", response_model=CameraOut, status_code=200, summary="Create or update a camera")
def upsert_camera(
    payload: CameraCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> CameraOut:
    """Register a camera, or update it when the camera id already exists."""
    if payload.source_type not in ("video", "rtsp"):
        raise HTTPException(status_code=422, detail="source_type must be video or rtsp")

    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)

    stmt = select(Camera).where(
        Camera.organization_id == organization_id,
        Camera.branch_id == branch_id,
        Camera.camera_id == payload.camera_id,
    )
    camera = db.execute(stmt).scalar_one_or_none()
    if camera is None:
        camera = Camera(
            organization_id=organization_id,
            branch_id=branch_id,
            camera_id=payload.camera_id,
            name=payload.name,
        )
        db.add(camera)
    camera.name = payload.name
    camera.source_type = payload.source_type
    camera.source_url = payload.source_url
    camera.resolution = payload.resolution
    camera.enabled = payload.enabled
    db.commit()
    return CameraOut.model_validate(camera)


@router.get("/{camera_id}", response_model=CameraOut, summary="Get one camera")
def get_camera(
    camera_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> CameraOut:
    stmt = select(Camera).where(
        Camera.organization_id == scope.organization_id,
        Camera.branch_id == scope.branch_id,
        Camera.camera_id == camera_id,
    )
    camera = db.execute(stmt).scalar_one_or_none()
    if camera is None:
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} was not found")
    return CameraOut.model_validate(camera)
