"""FastAPI entry point for the APOSIRA commerce service."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from apocore.app import create_app
from apocore.database import wait_for_database
from apocore.settings import get_settings

from app.api import customers, orders, products, sales, stock
from app.db import create_schema

logger = logging.getLogger("aposira.commerce")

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
    "aposira-commerce",
    service_version="1.0.0",
    lifespan=lifespan,
    description=(
        "APOSIRA retail operations API: product catalog, customers and loyalty, "
        "orders and fulfilment, the append-only stock ledger, and the audit trail."
    ),
    tags=[
        {"name": "products", "description": "Product catalog and pricing"},
        {"name": "stock", "description": "Stock balances and the movement ledger"},
        {"name": "orders", "description": "Checkout and order fulfilment"},
        {"name": "customers", "description": "Customers and loyalty points"},
        {"name": "audit", "description": "Immutable audit trail"},
        {"name": "sales", "description": "Completed sales feed for forecasting"},
        {"name": "health", "description": "Liveness and readiness probes"},
        {"name": "meta", "description": "Service metadata"},
    ],
)

prefix = settings.api_prefix
app.include_router(products.router, prefix=prefix)
app.include_router(stock.router, prefix=prefix)
app.include_router(orders.router, prefix=prefix)
app.include_router(customers.customers_router, prefix=prefix)
app.include_router(customers.loyalty_router, prefix=prefix)
app.include_router(customers.audit_router, prefix=prefix)
app.include_router(sales.router, prefix=prefix)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
