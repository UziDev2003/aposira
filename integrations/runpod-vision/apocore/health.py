"""Liveness and readiness endpoints.

`/health` is a liveness probe: it answers as long as the process is up and
never touches the database. `/ready` is a readiness probe: it confirms the
service can reach its database, which is what a load balancer needs before
routing traffic to it.
"""
from __future__ import annotations

from fastapi import APIRouter, Response, status

from apocore.database import database_is_healthy
from apocore.settings import Settings, get_settings


def create_health_router(
    service_name: str,
    service_version: str = "1.0.0",
) -> APIRouter:
    """Build the health router for a service."""
    router = APIRouter(tags=["health"])

    @router.get("/health", summary="Liveness probe")
    async def health() -> dict:
        return {"status": "healthy", "service": service_name, "version": service_version}

    @router.get("/ready", summary="Readiness probe")
    async def ready(response: Response) -> dict:
        healthy = database_is_healthy()
        if not healthy:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        settings: Settings = get_settings()
        return {
            "status": "ready" if healthy else "not_ready",
            "service": service_name,
            "version": service_version,
            "database": "up" if healthy else "down",
            "environment": settings.environment,
        }

    return router
