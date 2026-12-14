"""Pydantic request and response schemas for the vision service."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class CameraCreate(BaseModel):
    """Register or update a camera."""

    organization_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=255)
    source_type: str = Field(default="video", description="video or rtsp")
    source_url: str = Field(default="", max_length=1024)
    resolution: str = Field(default="", max_length=32)
    enabled: bool = True


class CameraOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: str
    branch_id: str
    camera_id: str
    name: str
    source_type: str
    source_url: str
    resolution: str
    enabled: bool
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class CameraList(BaseModel):
    data: List[CameraOut]
    count: int


class ZoneCreate(BaseModel):
    """Create or update a zone."""

    organization_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)
    camera_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    zone_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=255)
    zone_type: str = Field(default="general", description="entrance, checkout, shelf, restricted or custom")
    polygon: List[List[float]] = Field(default_factory=list, description="Polygon points as [x, y]")
    capacity: Optional[int] = None
    dwell_threshold: float = Field(default=120.0, ge=0)
    enabled: bool = True


class ZoneOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: str
    branch_id: str
    camera_id: Optional[str] = None
    zone_id: str
    name: str
    zone_type: str
    polygon: List[List[float]] = []
    capacity: Optional[int] = None
    dwell_threshold: float
    enabled: bool
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ZoneList(BaseModel):
    data: List[ZoneOut]
    count: int


class RunCreate(BaseModel):
    """Start processing a camera source."""

    organization_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1, max_length=128)
    source_type: Optional[str] = Field(default=None, description="video or rtsp")
    source_url: Optional[str] = Field(default=None, description="Overrides the camera source")
    model_size: Optional[str] = Field(default=None, description="YOLO model size: n, s, m, l, x")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    detect_classes: Optional[str] = Field(
        default=None, description="Comma-separated YOLO class ids"
    )
    device: Optional[str] = Field(default=None, description="cuda, cpu or mps")


class RunStartResponse(BaseModel):
    """The result of starting a run."""

    run_id: str
    status: str
    camera_id: str
    source: str


class RunOut(BaseModel):
    id: str
    camera_id: str
    source: str
    status: str
    frame: int
    total: int
    analysis_fps: Optional[float] = None
    analyzed_frames: Optional[int] = None
    started_at: Optional[str] = None
    updated_at: Optional[str] = None
    error: str = ""


class RunList(BaseModel):
    data: List[RunOut]
    count: int


class HeatmapDensity(BaseModel):
    columns: int
    rows: int
    values: list[list[float]]
    footfall: int
    coverage: float


class RunHeatmapOut(BaseModel):
    run_id: str
    camera_id: str
    heatmap: HeatmapDensity | None


class RunErrorOut(BaseModel):
    timestamp: Optional[str] = None
    stage: str
    frame: int
    message: str


class RunErrorList(BaseModel):
    data: List[RunErrorOut]
    count: int


class EventList(BaseModel):
    data: List[Dict[str, Any]] = []
    count: int


class AnalyticsSummary(BaseModel):
    """A snapshot of the current security picture for the scope."""

    organization_id: str
    branch_id: str
    cameras: int
    zones: int
    total_events: int
    unacknowledged_events: int
    by_type: Dict[str, int] = {}
    by_severity: Dict[str, int] = {}
    zone_occupancy: Dict[str, int] = {}
    footfall: int = 0
