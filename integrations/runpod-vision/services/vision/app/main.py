"""FastAPI entry point for the APOSIRA vision service.

The service starts and serves its API even when the GPU inference stack is
missing, so the container can report its own health and configuration before
the model weights and CUDA runtime are in place. Starting a processing run
is what requires OpenCV and YOLO.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import update

from apocore.app import create_app
from apocore.database import get_engine, get_session_factory, wait_for_database
from apocore.settings import get_settings

from app.api import analytics, cameras, events, runs, zones
from app.db import create_schema
from app.models import VisionRun, utcnow
from app.api.deps import vision_access

logger = logging.getLogger("aposira.vision")

settings = get_settings()


@asynccontextmanager
async def lifespan(app):
    """Wait for the database, then make sure the schema exists."""
    wait_for_database()
    engine = get_engine()
    if engine.dialect.name == "sqlite" and os.getenv("VISION_SQLITE_WAL") == "1":
        # Enable once before any workers open transactions. Use local disks only.
        with engine.connect() as db:
            mode = db.exec_driver_sql("PRAGMA journal_mode=WAL").scalar()
            logger.info("Vision SQLite journal mode is %s", mode)
    if settings.auto_create_schema:
        create_schema()
    else:
        logger.info("AUTO_CREATE_SCHEMA is off; run the Alembic migrations")

    with get_session_factory()() as session:
        session.execute(update(VisionRun).where(VisionRun.status == "running").values(
            status="interrupted", error="Vision service restarted. Start a new run to resume processing.",
            updated_at=utcnow(),
        ))
        session.commit()

    try:
        import cv2  # noqa: F401

        logger.info("OpenCV is available")
    except Exception as exc:
        logger.warning("OpenCV is not installed: %s. Processing runs will fail.", exc)
    if os.getenv("VISION_BATCH_INFERENCE") == "1" and settings.vision_device.startswith("cuda"):
        try:
            import numpy as np
            from app.pipeline.detector.shared_model import load_model

            pose = Path(os.getenv("VISION_POSE_WEIGHTS_DIR") or ".") / os.getenv("VISION_POSE_MODEL", "yolo26s-pose.pt")
            for weights, size in ((settings.vision_model_path, 640), (str(pose), 416)):
                if weights and Path(weights).is_file():
                    model = load_model(str(weights), settings.vision_device)
                    model.predict(np.zeros((size, size, 3), dtype=np.uint8), imgsz=size,
                                  device=settings.vision_device, verbose=False)
        except Exception as exc:
            logger.warning("GPU warmup failed. Will retry at run start: %s", exc)
    yield


app = create_app(
    "aposira-vision",
    service_version="1.0.0",
    lifespan=lifespan,
    description=(
        "APOSIRA store vision API: camera and zone configuration, video and RTSP "
        "processing runs, the security event timeline and alert acknowledgement. "
        "Processing runs require a GPU and the CUDA inference stack."
    ),
    tags=[
        {"name": "cameras", "description": "Camera configuration"},
        {"name": "zones", "description": "Zone polygons and thresholds"},
        {"name": "runs", "description": "Video and RTSP processing runs"},
        {"name": "events", "description": "Security event timeline"},
        {"name": "analytics", "description": "Security summary"},
        {"name": "health", "description": "Liveness and readiness probes"},
        {"name": "meta", "description": "Service metadata"},
    ],
)

for router in (cameras.router, zones.router, runs.router, events.router, analytics.router):
    app.include_router(router, prefix=settings.api_prefix, dependencies=[Depends(vision_access)])


dashboard_directory = os.getenv("VISION_FRONTEND_DIR")
if dashboard_directory:
    dashboard = Path(dashboard_directory).resolve()
    index = dashboard / "index.html"
    if not index.is_file():
        raise RuntimeError("VISION_FRONTEND_DIR must point to the built dashboard directory")
    app.mount("/assets", StaticFiles(directory=dashboard / "assets"), name="dashboard-assets")

    @app.get("/dashboard", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
