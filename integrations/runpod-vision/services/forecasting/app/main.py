"""FastAPI entry point for the APOSIRA forecasting service."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from apocore.app import create_app
from apocore.database import wait_for_database
from apocore.settings import get_settings

from app.api import data, forecast, inventory, reports, external
from app.db import create_schema

logger = logging.getLogger("aposira.forecasting")

settings = get_settings()


@asynccontextmanager
async def lifespan(app):
    """Wait for the database, then make sure the schema exists."""
    wait_for_database()
    if settings.auto_create_schema:
        create_schema()
    else:
        logger.info("AUTO_CREATE_SCHEMA is off; run the Alembic migrations")
    yield


app = create_app(
    "aposira-forecasting",
    service_version="1.0.0",
    lifespan=lifespan,
    description=(
        "APOSIRA demand forecasting and inventory optimisation API: sales history "
        "ingestion, forecasting (seasonal naive, LightGBM, Prophet, ensemble), "
        "inventory optimisation (EOQ, safety stock, reorder point, ABC analysis, "
        "policy simulator) and report export."
    ),
    tags=[
        {"name": "data", "description": "Sales history ingestion and retrieval"},
        {"name": "forecast", "description": "Demand forecasting"},
        {"name": "inventory", "description": "Inventory optimisation"},
        {"name": "reports", "description": "Report export"},
        {"name": "health", "description": "Liveness and readiness probes"},
        {"name": "meta", "description": "Service metadata"},
    ],
)

prefix = settings.api_prefix
app.include_router(data.router, prefix=prefix)
app.include_router(forecast.router, prefix=prefix)
app.include_router(inventory.router, prefix=prefix)
app.include_router(reports.router, prefix=prefix)
app.include_router(external.router, prefix=prefix)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
