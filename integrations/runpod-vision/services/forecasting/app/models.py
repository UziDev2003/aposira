"""SQLAlchemy models for the APOSIRA forecasting service.

These tables replace the SQLite schema in
`aposira/forecasting/backend/database.py`. Column names are kept identical to
the original so the ported algorithms and the existing API contract continue
to work unchanged.

Types are portable so the same models run on PostgreSQL (production) and
SQLite (the unit test suite).
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Index,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp used as a column default."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for the forecasting service."""


class Store(Base):
    """A retail store."""

    __tablename__ = "stores"

    store_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    store_name: Mapped[str] = mapped_column(String(255), nullable=False)
    city: Mapped[str | None] = mapped_column(String(128), nullable=True)
    area: Mapped[str | None] = mapped_column(String(128), nullable=True)
    store_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    size_sqft: Mapped[int | None] = mapped_column(Integer, nullable=True)
    opening_date: Mapped[str | None] = mapped_column(String(32), nullable=True)


class Product(Base):
    """A product with its cost and lead time."""

    __tablename__ = "products"

    sku_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    subcategory: Mapped[str | None] = mapped_column(String(128), nullable=True)
    unit_cost: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    unit_price: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    supplier: Mapped[str | None] = mapped_column(String(255), nullable=True)
    lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    min_order_qty: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Sale(Base):
    """One day of sales for one SKU in one store."""

    __tablename__ = "sales"
    __table_args__ = (
        Index("ix_sales_store_sku_date", "store_id", "sku", "date"),
        Index("uq_sales_daily", "store_id", "sku", "date", unique=True),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    date: Mapped[date] = mapped_column(Date, nullable=False)
    sku: Mapped[str] = mapped_column(String(128), nullable=False)
    store_id: Mapped[str] = mapped_column(String(128), nullable=False)
    sales_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    promotion_flag: Mapped[int] = mapped_column(Integer, default=0)


class Forecast(Base):
    """A stored forecast result."""

    __tablename__ = "forecasts"
    __table_args__ = (
        Index("ix_forecasts_store_sku_date", "store_id", "sku", "forecast_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(128), nullable=False)
    store_id: Mapped[str] = mapped_column(String(128), nullable=False)
    forecast_date: Mapped[date] = mapped_column(Date, nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_qty: Mapped[float] = mapped_column(Numeric(18, 4), nullable=False)
    lower_bound: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    upper_bound: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    model_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class InventoryRecommendation(Base):
    """The latest inventory plan for a SKU and store."""

    __tablename__ = "inventory_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(128), nullable=False)
    store_id: Mapped[str] = mapped_column(String(128), nullable=False)
    eoq: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    safety_stock: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    reorder_point: Mapped[float | None] = mapped_column(Numeric(18, 4), nullable=True)
    service_level: Mapped[float | None] = mapped_column(Numeric(6, 5), nullable=True)
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class ModelMetric(Base):
    """A logged model metric."""

    __tablename__ = "model_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)
    sku: Mapped[str | None] = mapped_column(String(128), nullable=True)
    store_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_value: Mapped[float] = mapped_column(Numeric(18, 6), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Alert(Base):
    """A low-stock or other inventory alert."""

    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_resolved", "is_resolved", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(128), nullable=False)
    store_id: Mapped[str] = mapped_column(String(128), nullable=False)
    alert_type: Mapped[str] = mapped_column(String(64), nullable=False)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    severity: Mapped[str] = mapped_column(String(32), default="warning")
    is_resolved: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ExternalSnapshot(Base):
    """Attributed cache, separate from the sales ledger."""
    __tablename__ = "external_signal_snapshots"
    source: Mapped[str] = mapped_column(String(64), primary_key=True)
    store_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


class ForecastRun(Base):
    __tablename__ = "forecast_runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sku: Mapped[str] = mapped_column(String(128), index=True)
    store_id: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    details_json: Mapped[str] = mapped_column(Text, nullable=False)
