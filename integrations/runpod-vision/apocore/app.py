"""FastAPI application factory shared by the APOSIRA services.

`create_app` wires the cross-cutting concerns in one place so each service's
`main.py` only declares its own routes and lifespan behaviour.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Callable, List, Optional

from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.middleware.cors import CORSMiddleware

from apocore.errors import install_error_handlers
from apocore.health import create_health_router
from apocore.logging import configure_logging
from apocore.settings import Settings, get_settings

logger = logging.getLogger("apocore.app")


def create_app(
    service_name: str,
    service_version: str = "1.0.0",
    *,
    settings: Optional[Settings] = None,
    lifespan: Optional[Callable] = None,
    description: str = "",
    extra_routes: Optional[List] = None,
    tags: Optional[list] = None,
) -> FastAPI:
    """Build a configured FastAPI application.

    Args:
        service_name: Dotted or plain service name, e.g. `aposira-commerce`.
        service_version: Reported by the health endpoints.
        settings: Override the environment settings (tests).
        lifespan: Optional async context manager used as the app lifespan.
        description: OpenAPI description.
        extra_routes: Extra routes to include.
        tags: OpenAPI tag metadata.
    """
    settings = settings or get_settings()
    configure_logging(settings)

    app = FastAPI(
        title=f"APOSIRA {service_name.title()} API",
        description=description or f"APOSIRA {service_name} service",
        version=service_version,
        lifespan=lifespan,
        openapi_tags=tags,
        docs_url=None, redoc_url=None, openapi_url=None,
    )

    def forwarded_prefix(request: Request) -> str:
        prefix = request.headers.get("X-Forwarded-Prefix", "").rstrip("/")
        # Gateway namespaces are simple path segments. Ignore malformed values.
        if prefix and (not prefix.startswith("/") or any(
                character not in "/abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                for character in prefix)):
            return ""
        return prefix

    @app.get("/openapi.json", include_in_schema=False)
    async def openapi_document(request: Request):
        # Keep the shared cached schema independent of the request's gateway path.
        return {**app.openapi(), "servers": [{"url": forwarded_prefix(request) or "/"}]}

    @app.get("/docs", include_in_schema=False)
    async def swagger_docs(request: Request):
        return get_swagger_ui_html(
            openapi_url=f"{forwarded_prefix(request)}/openapi.json",
            title=f"{app.title} documentation")

    @app.get("/redoc", include_in_schema=False)
    async def redoc_docs(request: Request):
        return get_redoc_html(openapi_url=f"{forwarded_prefix(request)}/openapi.json", title=app.title)

    origins = settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False if "*" in origins else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    install_error_handlers(app)

    # The health router is mounted twice: at the service root, which is what
    # container and load balancer probes use, and under the API prefix, so a
    # client following the documented namespace finds it too.
    health_router = create_health_router(service_name, service_version)
    app.include_router(health_router)
    if settings.api_prefix:
        app.include_router(health_router, prefix=settings.api_prefix)

    for route in extra_routes or []:
        app.include_router(route)

    @app.get("/", tags=["meta"], summary="Service banner")
    async def root() -> dict:
        return {
            "service": service_name,
            "version": service_version,
            "environment": settings.environment,
            "api_prefix": settings.api_prefix,
            "docs": "/docs",
        }

    logger.info("%s v%s initialised (environment=%s)", service_name, service_version, settings.environment)
    return app


@asynccontextmanager
async def database_lifespan(app: FastAPI):
    """Lifespan that waits for PostgreSQL before the service accepts traffic."""
    from apocore.database import wait_for_database

    wait_for_database()
    logger.info("Database connection established")
    yield
    from apocore.database import dispose_engine

    dispose_engine()
