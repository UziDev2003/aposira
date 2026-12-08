"""HTTP routers for the vision service."""
from __future__ import annotations

from app.api import analytics, cameras, events, runs, zones

__all__ = ["cameras", "zones", "runs", "events", "analytics"]
