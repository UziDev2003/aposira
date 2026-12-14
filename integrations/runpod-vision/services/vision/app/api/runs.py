"""Processing run endpoints."""
from __future__ import annotations

import logging
import os
import asyncio
import struct
import tempfile
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from apocore.database import get_db, get_session_factory
from apocore.tenancy import Scope, resolve_scope, resolve_scope_optional

from app.api.deps import pick_branch, pick_organization
from app.models import Camera, VisionEvent, VisionRun
from app.pipeline.alerts.run_store import RunStore
from app.schemas import RunCreate, RunErrorList, RunHeatmapOut, RunList, RunOut, RunStartResponse
from app.worker import CameraBusy, worker

logger = logging.getLogger("aposira.vision.api")

router = APIRouter(prefix="/runs", tags=["runs"])
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@router.get("/live/capabilities", summary="Check live Vision compatibility")
def live_capabilities():
    return {"live_version": 1, "max_upload_bytes": MAX_UPLOAD_BYTES, "preview_stream": True, "heatmap": True}


@router.post("/upload", response_model=RunStartResponse, status_code=202)
def upload_run(file: UploadFile = File(...), camera_id: str = Form(min_length=1, max_length=128),
               scope: Scope = Depends(resolve_scope)) -> RunStartResponse:
    branch = pick_branch(scope, None)
    extension = Path(file.filename or "").suffix.lower()
    if extension not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(415, "Choose an MP4, MOV, AVI, MKV or WebM video")
    if file.size is not None and not 0 < file.size <= MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Choose a nonempty video up to 50 MiB")
    if worker.is_running(scope.organization_id, branch, camera_id):
        raise HTTPException(409, "This camera already has a running job")

    filename = "Uploaded " + extension[1:].upper() + " video"
    temporary_path = None
    handed_off = False
    try:
        with tempfile.NamedTemporaryFile(prefix="aposira-vision-", suffix=extension,
                                         dir=os.getenv("VISION_UPLOAD_DIR"), delete=False) as temporary:
            temporary_path = Path(temporary.name)
            total = 0
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Video exceeds the 50 MiB upload limit")
                temporary.write(chunk)
        if not total:
            raise HTTPException(422, "The video file is empty")
        run_id = worker.start(scope.organization_id, branch, camera_id, str(temporary_path), {
            "source_type": "video", "temporary_upload": True, "source_label": filename,
        })
        handed_off = True
    except CameraBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    finally:
        if temporary_path is not None and not handed_off:
            temporary_path.unlink(missing_ok=True)
    return RunStartResponse(run_id=run_id, status="running", camera_id=camera_id, source=filename)


@router.post("", response_model=RunStartResponse, status_code=202, summary="Start a processing run")
def start_run(
    payload: RunCreate,
    scope: Optional[Scope] = Depends(resolve_scope_optional),
    db: Session = Depends(get_db),
) -> RunStartResponse:
    """Start processing a camera source in the background.

    The camera must be registered and the inference stack (OpenCV, YOLO) must
    be installed on this host. Only one run per camera may be active.
    """
    organization_id = pick_organization(scope, payload.organization_id)
    branch_id = pick_branch(scope, payload.branch_id)

    stmt = select(Camera).where(
        Camera.organization_id == organization_id,
        Camera.branch_id == branch_id,
        Camera.camera_id == payload.camera_id,
    )
    camera = db.execute(stmt).scalar_one_or_none()
    if camera is None:
        raise HTTPException(
            status_code=404, detail=f"Camera {payload.camera_id} was not found"
        )
    if not camera.enabled:
        raise HTTPException(status_code=409, detail=f"Camera {payload.camera_id} is disabled")

    if worker.is_running(organization_id, branch_id, payload.camera_id):
        raise HTTPException(
            status_code=409,
            detail=f"A run is already processing camera {payload.camera_id}",
        )

    source_type = payload.source_type or camera.source_type
    source = payload.source_url or camera.source_url
    if not source:
        raise HTTPException(
            status_code=422,
            detail="No source to process. Set the camera source or pass source_url.",
        )

    if source_type not in {"rtsp", "video"}:
        raise HTTPException(422, "Choose a video or RTSP source")
    if source_type == "video" and os.getenv("VISION_ALLOW_LOCAL_FILES", "true").lower() == "false":
        raise HTTPException(422, "Use the upload endpoint to start a video run")
    if source_type == "rtsp":
        try:
            parsed = urlsplit(source)
            valid_source = parsed.scheme in {"rtsp", "rtsps"} and bool(parsed.hostname)
        except ValueError:
            valid_source = False
        if not valid_source:
            raise HTTPException(422, "Enter a valid rtsp:// or rtsps:// camera address")

    options = {
        "model_size": payload.model_size,
        "confidence": payload.confidence,
        "detect_classes": payload.detect_classes,
        "device": payload.device,
        "source_type": source_type,
        "source_label": "RTSP camera" if source_type == "rtsp" else "Video source",
    }
    try:
        run_id = worker.start(organization_id, branch_id, payload.camera_id, source, options)
    except CameraBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        logger.exception("Could not start the vision run")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return RunStartResponse(
        run_id=run_id, status="running", camera_id=payload.camera_id, source=options["source_label"]
    )


@router.get("", response_model=RunList, summary="List processing runs")
def list_runs(
    scope: Scope = Depends(resolve_scope),
    limit: int = 50,
    db: Session = Depends(get_db),
) -> RunList:
    """The most recent runs for the scope, newest first."""
    store = RunStore(db, scope.organization_id, scope.branch_id)
    rows = store.recent(limit)
    return RunList(data=[RunOut(**row) for row in rows], count=len(rows))


def _scoped_run(run_id: str, scope: Scope, db: Session) -> VisionRun:
    stmt = select(VisionRun).where(
        VisionRun.id == run_id,
        VisionRun.organization_id == scope.organization_id,
        VisionRun.branch_id == scope.branch_id,
    )
    run = db.execute(stmt).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} was not found")
    return run


@router.get("/{run_id}", response_model=RunOut, summary="Get one run")
def get_run(
    run_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> RunOut:
    run = _scoped_run(run_id, scope, db)
    return RunOut(
        id=run.id,
        camera_id=run.camera_id,
        source=run.source,
        status=run.status,
        frame=run.frame,
        total=run.total,
        analysis_fps=(run.summary or {}).get("fps"),
        analyzed_frames=(run.summary or {}).get("frames"),
        started_at=run.started_at.isoformat() if run.started_at else None,
        updated_at=run.updated_at.isoformat() if run.updated_at else None,
        error=run.error or "",
    )


@router.get("/{run_id}/heatmap", response_model=RunHeatmapOut, summary="Tracked activity heatmap for a run")
def get_run_heatmap(run_id: str, response: Response, scope: Scope = Depends(resolve_scope),
                    db: Session = Depends(get_db)) -> RunHeatmapOut:
    run = _scoped_run(run_id, scope, db)
    response.headers["Cache-Control"] = "no-store"
    return RunHeatmapOut(run_id=run.id, camera_id=run.camera_id, heatmap=(run.summary or {}).get("heatmap"))


@router.get("/{run_id}/errors", response_model=RunErrorList, summary="Run diagnostics")
def get_run_errors(
    run_id: str,
    scope: Scope = Depends(resolve_scope),
    db: Session = Depends(get_db),
) -> RunErrorList:
    """The stage-level diagnostics recorded during a run."""
    store = RunStore(db, scope.organization_id, scope.branch_id)
    rows = store.errors(run_id)
    return RunErrorList(data=rows, count=len(rows))


@router.get("/{run_id}/live", summary="Read new events and progress for a run")
def live_run(run_id: str, response: Response, after: int = Query(default=0, ge=0),
             scope: Scope = Depends(resolve_scope), db: Session = Depends(get_db)):
    run = get_run(run_id, scope, db)
    sequence = VisionEvent.payload["sequence"].as_integer()
    rows = db.scalars(select(VisionEvent).where(
        VisionEvent.organization_id == scope.organization_id,
        VisionEvent.branch_id == scope.branch_id,
        VisionEvent.camera_id == run.camera_id,
        VisionEvent.payload["run_id"].as_string() == run_id,
        sequence > after,
    ).order_by(sequence).limit(101)).all()
    events = []
    for row in rows[:100]:
        event = dict(row.payload)
        event.pop("snapshot_path", None)
        event["acknowledged_at"] = row.acknowledged_at
        events.append(event)
    preview = worker.preview(run_id)
    diagnostics = RunStore(db, scope.organization_id, scope.branch_id).errors(run_id, limit=15)
    response.headers["Cache-Control"] = "no-store"
    return {"run": run, "events": events, "after": events[-1]["sequence"] if events else after,
            "more": len(rows) > 100, "preview_frame": preview[0] if preview else None,
            "preview_size": {"width": preview[2], "height": preview[3]} if preview else None,
            "diagnostics": diagnostics}


@router.get("/{run_id}/preview", summary="Latest annotated JPEG preview")
def preview_run(run_id: str, scope: Scope = Depends(resolve_scope), db: Session = Depends(get_db)):
    get_run(run_id, scope, db)
    preview = worker.preview(run_id)
    if preview is None:
        raise HTTPException(404, "No preview frame available for this run")
    return Response(preview[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{run_id}/preview/stream", summary="Stream length-prefixed JPEG preview frames")
def stream_preview(run_id: str, scope: Scope = Depends(resolve_scope)):
    with get_session_factory()() as session:
        get_run(run_id, scope, session)

    async def frames():
        previous = 0
        # StreamingResponse cancels this generator on disconnect. A fixed
        # deadline here forced every viewer to miss a round trip every 30 s.
        while True:
            preview = worker.preview(run_id)
            if preview is not None and preview[0] != previous:
                previous, jpeg = preview[:2]
                yield struct.pack("!I", len(jpeg)) + jpeg
            if not worker.is_active(run_id):
                return
            await asyncio.sleep(0.012)

    return StreamingResponse(
        frames(), media_type="application/octet-stream",
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post("/{run_id}/stop", status_code=202)
def stop_run(run_id: str, scope: Scope = Depends(resolve_scope), db: Session = Depends(get_db)):
    run = get_run(run_id, scope, db)
    if run.status != "running":
        return {"status": run.status}
    if not worker.stop(run_id):
        raise HTTPException(409, "This run is no longer active")
    return {"status": "stopping"}
