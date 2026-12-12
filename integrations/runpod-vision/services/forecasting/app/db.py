"""Database access for the forecasting service.

This replaces `aposira/forecasting/backend/database.py`. The public method
names and return types match the original so the ported algorithms and the
existing API contract are unchanged: every read returns a pandas DataFrame
and every write takes a DataFrame or a dictionary.

The implementation uses SQLAlchemy rather than `to_sql`, which keeps the
schema under Alembic's control and avoids the "replace" semantics the
original used when loading sample data.
"""
from __future__ import annotations

import logging
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import delete, func, insert, select, inspect, text
from sqlalchemy.orm import Session

from app.models import (
    Alert,
    Base,
    Forecast,
    InventoryRecommendation,
    ModelMetric,
    Product,
    Sale,
    Store,
)

logger = logging.getLogger("aposira.forecasting.db")

#: Sample CSV directory, resolved relative to the package.
SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

SALES_COLUMNS = ["date", "sku", "store_id", "sales_qty", "unit_price", "promotion_flag"]


def _as_date(value: Any) -> Optional[date]:
    """Coerce a pandas timestamp or string into a `datetime.date`."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        parsed = pd.to_datetime(value)
    except (ValueError, TypeError):
        return None
    if pd.isna(parsed):
        return None
    return parsed.date()


def _as_date_column(series: "pd.Series") -> List[Optional[date]]:
    """Coerce a whole column of dates at once.

    Parsing each row on its own is orders of magnitude slower than letting
    pandas vectorise it, which matters for the 110,000-row sample dataset.
    """
    if series is None or len(series) == 0:
        return []
    parsed = pd.to_datetime(series, errors="coerce")
    return [None if pd.isna(value) else value.date() for value in parsed]


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


class ForecastingDatabase:
    """Repository over the forecasting tables."""

    def __init__(self, session: Session):
        self.session = session

    # ── Reads ───────────────────────────────────────────────────────────────

    def get_sales_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        sku: Optional[str] = None,
        store_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Sales rows with optional filters, as a DataFrame."""
        stmt = select(Sale)
        if start_date:
            stmt = stmt.where(Sale.date >= _as_date(start_date))
        if end_date:
            stmt = stmt.where(Sale.date <= _as_date(end_date))
        if sku:
            stmt = stmt.where(Sale.sku == sku)
        if store_id:
            stmt = stmt.where(Sale.store_id == store_id)
        stmt = stmt.order_by(Sale.date, Sale.id)
        if limit is not None:
            stmt = stmt.limit(limit)
        rows = self.session.execute(stmt).scalars().all()
        records = [
            {
                "date": row.date,
                "sku": row.sku,
                "store_id": row.store_id,
                "sales_qty": row.sales_qty,
                "unit_price": _as_float(row.unit_price),
                "promotion_flag": row.promotion_flag,
            }
            for row in rows
        ]
        return pd.DataFrame(records, columns=SALES_COLUMNS)

    def get_products(self) -> pd.DataFrame:
        """Every product as a DataFrame."""
        stmt = select(Product).order_by(Product.sku_id)
        rows = self.session.execute(stmt).scalars().all()
        records = [
            {
                "sku_id": row.sku_id,
                "product_name": row.product_name,
                "category": row.category,
                "subcategory": row.subcategory,
                "unit_cost": _as_float(row.unit_cost),
                "unit_price": _as_float(row.unit_price),
                "supplier": row.supplier,
                "lead_time_days": row.lead_time_days,
                "min_order_qty": row.min_order_qty,
            }
            for row in rows
        ]
        return pd.DataFrame(
            records,
            columns=[
                "sku_id",
                "product_name",
                "category",
                "subcategory",
                "unit_cost",
                "unit_price",
                "supplier",
                "lead_time_days",
                "min_order_qty",
            ],
        )

    def get_stores(self) -> pd.DataFrame:
        """Every store as a DataFrame."""
        stmt = select(Store).order_by(Store.store_id)
        rows = self.session.execute(stmt).scalars().all()
        records = [
            {
                "store_id": row.store_id,
                "store_name": row.store_name,
                "city": row.city,
                "area": row.area,
                "store_type": row.store_type,
                "size_sqft": row.size_sqft,
                "opening_date": row.opening_date,
            }
            for row in rows
        ]
        return pd.DataFrame(
            records,
            columns=[
                "store_id",
                "store_name",
                "city",
                "area",
                "store_type",
                "size_sqft",
                "opening_date",
            ],
        )

    def get_forecasts(self, sku: str, store_id: str, limit: int = 30) -> pd.DataFrame:
        """The most recent stored forecasts for a SKU and store."""
        stmt = (
            select(Forecast)
            .where(Forecast.sku == sku, Forecast.store_id == store_id)
            .order_by(Forecast.forecast_date.desc(), Forecast.id.desc())
            .limit(limit)
        )
        rows = self.session.execute(stmt).scalars().all()
        records = [
            {
                "id": row.id,
                "sku": row.sku,
                "store_id": row.store_id,
                "forecast_date": row.forecast_date,
                "horizon_days": row.horizon_days,
                "predicted_qty": _as_float(row.predicted_qty),
                "lower_bound": _as_float(row.lower_bound),
                "upper_bound": _as_float(row.upper_bound),
                "model_type": row.model_type,
                "created_at": row.created_at,
            }
            for row in rows
        ]
        return pd.DataFrame(
            records,
            columns=[
                "id",
                "sku",
                "store_id",
                "forecast_date",
                "horizon_days",
                "predicted_qty",
                "lower_bound",
                "upper_bound",
                "model_type",
                "created_at",
            ],
        )

    # ── Writes ──────────────────────────────────────────────────────────────

    def save_forecast(self, forecast_df: pd.DataFrame) -> int:
        """Persist a forecast DataFrame.

        Keeps the original rename behaviour (`date` -> `forecast_date`,
        `forecast` -> `predicted_qty`) and derives `horizon_days` from the
        row count when it is absent.
        """
        if forecast_df is None or forecast_df.empty:
            return 0
        frame = forecast_df.rename(
            columns={"date": "forecast_date", "forecast": "predicted_qty"}
        ).copy()
        if "horizon_days" not in frame.columns:
            frame["horizon_days"] = len(frame)
        count = 0
        rows: list = []
        for record in frame.to_dict(orient="records"):
            rows.append(
                {
                    "sku": record.get("sku"),
                    "store_id": record.get("store_id"),
                    "forecast_date": _as_date(record.get("forecast_date")),
                    "horizon_days": int(record.get("horizon_days") or 0),
                    "predicted_qty": _as_float(record.get("predicted_qty")) or 0.0,
                    "lower_bound": _as_float(record.get("lower_bound")),
                    "upper_bound": _as_float(record.get("upper_bound")),
                    "model_type": record.get("model_type"),
                }
            )
        if rows:
            self.session.execute(insert(Forecast), rows)
            self.session.flush()
        return count

    def save_sales(self, frame: pd.DataFrame) -> int:
        """Persist validated sales rows.

        Uses a bulk insert. The sample dataset holds around 110,000 rows, so
        inserting them one at a time is far too slow.
        """
        if frame is None or frame.empty:
            return 0
        dates = _as_date_column(frame["date"]) if "date" in frame.columns else []
        rows = []
        for index, record in enumerate(frame.to_dict(orient="records")):
            rows.append(
                {
                    "date": dates[index] if index < len(dates) else None,
                    "sku": str(record.get("sku")),
                    "store_id": str(record.get("store_id")),
                    "sales_qty": int(record.get("sales_qty") or 0),
                    "unit_price": _as_float(record.get("unit_price")),
                    "promotion_flag": int(record.get("promotion_flag") or 0),
                }
            )
        if rows:
            dialect = self.session.get_bind().dialect.name
            if dialect == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as daily_insert
            elif dialect == "sqlite":
                from sqlalchemy.dialects.sqlite import insert as daily_insert
            else:
                raise ValueError("Sales ingestion supports PostgreSQL and SQLite")
            # A feed is a daily snapshot. Later values correct the same daily key.
            unique_rows = {(row["store_id"], row["sku"], row["date"]): row for row in rows}
            statement = daily_insert(Sale)
            statement = statement.on_conflict_do_update(
                index_elements=["store_id", "sku", "date"],
                set_={column: getattr(statement.excluded, column)
                      for column in ("sales_qty", "unit_price", "promotion_flag")})
            self.session.execute(statement, list(unique_rows.values()))
            self.session.flush()
        return len(rows)

    def save_inventory_recommendation(self, recommendation: Dict[str, Any]) -> None:
        """Store the latest plan for a SKU and store, replacing any earlier one."""
        existing = self.session.execute(
            select(InventoryRecommendation).where(
                InventoryRecommendation.sku == recommendation.get("sku"),
                InventoryRecommendation.store_id == recommendation.get("store_id"),
            )
        ).scalar_one_or_none()
        if existing is None:
            existing = InventoryRecommendation(
                sku=recommendation.get("sku"), store_id=recommendation.get("store_id")
            )
            self.session.add(existing)
        existing.eoq = _as_float(recommendation.get("eoq"))
        existing.safety_stock = _as_float(recommendation.get("safety_stock"))
        existing.reorder_point = _as_float(recommendation.get("reorder_point"))
        existing.service_level = _as_float(recommendation.get("service_level"))
        existing.last_updated = datetime.now().astimezone()
        self.session.flush()

    def log_metric(
        self,
        model_type: str,
        metric_name: str,
        metric_value: float,
        sku: Optional[str] = None,
        store_id: Optional[str] = None,
    ) -> None:
        """Record a model metric."""
        self.session.add(
            ModelMetric(
                model_type=model_type,
                sku=sku,
                store_id=store_id,
                metric_name=metric_name,
                metric_value=metric_value,
            )
        )
        self.session.flush()

    def get_metrics(self, model_type: Optional[str] = None) -> pd.DataFrame:
        """Logged metrics, newest first."""
        stmt = select(ModelMetric)
        if model_type:
            stmt = stmt.where(ModelMetric.model_type == model_type)
        stmt = stmt.order_by(ModelMetric.created_at.desc(), ModelMetric.id.desc())
        rows = self.session.execute(stmt).scalars().all()
        records = [
            {
                "id": row.id,
                "model_type": row.model_type,
                "sku": row.sku,
                "store_id": row.store_id,
                "metric_name": row.metric_name,
                "metric_value": _as_float(row.metric_value),
                "created_at": row.created_at,
            }
            for row in rows
        ]
        return pd.DataFrame(
            records,
            columns=[
                "id",
                "model_type",
                "sku",
                "store_id",
                "metric_name",
                "metric_value",
                "created_at",
            ],
        )

    def create_alert(
        self,
        sku: str,
        store_id: str,
        alert_type: str,
        message: str,
        severity: str = "warning",
    ) -> None:
        """Create an alert."""
        self.session.add(
            Alert(
                sku=sku,
                store_id=store_id,
                alert_type=alert_type,
                message=message,
                severity=severity,
                is_resolved=0,
            )
        )
        self.session.flush()

    def get_alerts(self, unresolved_only: bool = True) -> pd.DataFrame:
        """Alerts, newest first."""
        stmt = select(Alert)
        if unresolved_only:
            stmt = stmt.where(Alert.is_resolved == 0)
        stmt = stmt.order_by(Alert.created_at.desc(), Alert.id.desc())
        rows = self.session.execute(stmt).scalars().all()
        records = [
            {
                "id": row.id,
                "sku": row.sku,
                "store_id": row.store_id,
                "alert_type": row.alert_type,
                "message": row.message,
                "severity": row.severity,
                "is_resolved": row.is_resolved,
                "created_at": row.created_at,
            }
            for row in rows
        ]
        return pd.DataFrame(
            records,
            columns=[
                "id",
                "sku",
                "store_id",
                "alert_type",
                "message",
                "severity",
                "is_resolved",
                "created_at",
            ],
        )

    # ── Sample data ─────────────────────────────────────────────────────────

    def load_sample_data(self) -> Dict[str, int]:
        """Load the bundled sample dataset, replacing any existing rows."""
        stores_df = pd.read_csv(SAMPLE_DATA_DIR / "sample_stores.csv")
        products_df = pd.read_csv(SAMPLE_DATA_DIR / "sample_products.csv")
        sales_df = pd.read_csv(SAMPLE_DATA_DIR / "sample_sales.csv")

        self.session.execute(delete(Sale))
        self.session.execute(delete(Store))
        self.session.execute(delete(Product))
        self.session.flush()

        store_rows = [
            {
                "store_id": str(record["store_id"]),
                "store_name": str(record.get("store_name") or record["store_id"]),
                "city": record.get("city"),
                "area": record.get("area"),
                "store_type": record.get("store_type"),
                "size_sqft": _int_or_none(record.get("size_sqft")),
                "opening_date": None
                if record.get("opening_date") is None
                else str(record.get("opening_date")),
            }
            for record in stores_df.to_dict(orient="records")
        ]
        product_rows = [
            {
                "sku_id": str(record["sku_id"]),
                "product_name": str(record.get("product_name") or record["sku_id"]),
                "category": record.get("category"),
                "subcategory": record.get("subcategory"),
                "unit_cost": _as_float(record.get("unit_cost")),
                "unit_price": _as_float(record.get("unit_price")),
                "supplier": record.get("supplier"),
                "lead_time_days": _int_or_none(record.get("lead_time_days")),
                "min_order_qty": _int_or_none(record.get("min_order_qty")),
            }
            for record in products_df.to_dict(orient="records")
        ]
        sale_dates = (
            _as_date_column(sales_df["date"]) if "date" in sales_df.columns else []
        )
        sale_rows = [
            {
                "date": sale_dates[index] if index < len(sale_dates) else None,
                "sku": str(record.get("sku")),
                "store_id": str(record.get("store_id")),
                "sales_qty": int(record.get("sales_qty") or 0),
                "unit_price": _as_float(record.get("unit_price")),
                "promotion_flag": int(record.get("promotion_flag") or 0),
            }
            for index, record in enumerate(sales_df.to_dict(orient="records"))
        ]

        # Bulk inserts. The sample sales file holds around 110,000 rows.
        if store_rows:
            self.session.execute(insert(Store), store_rows)
        if product_rows:
            self.session.execute(insert(Product), product_rows)
        if sale_rows:
            self.session.execute(insert(Sale), sale_rows)
        self.session.flush()
        return {
            "stores": len(stores_df),
            "products": len(products_df),
            "sales": len(sales_df),
        }


def _int_or_none(value: Any) -> Optional[int]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def get_database(session: Session) -> ForecastingDatabase:
    """Build a repository bound to a session."""
    return ForecastingDatabase(session)


def ensure_daily_sales_index(connection):
    """Upgrade development databases created before daily ingestion was idempotent."""
    indexes = inspect(connection).get_indexes("sales")
    if any(index["name"] == "uq_sales_daily" for index in indexes):
        return
    if connection.dialect.name == "postgresql":
        connection.execute(text("LOCK TABLE sales IN SHARE ROW EXCLUSIVE MODE"))
    # Keep the most recently ingested snapshot for each daily key.
    connection.execute(text("""DELETE FROM sales WHERE id IN (
        SELECT id FROM (SELECT id, ROW_NUMBER() OVER (
            PARTITION BY store_id, sku, date ORDER BY id DESC) AS occurrence
            FROM sales) duplicates WHERE occurrence > 1)"""))
    connection.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_sales_daily ON sales (store_id, sku, date)"))


def create_schema(engine=None) -> None:
    """Create any missing tables.

    A development convenience so a fresh database works without running
    Alembic. Production deployments should run the migrations instead.
    """
    from sqlalchemy import inspect

    from apocore.database import get_engine

    engine = engine or get_engine()
    Base.metadata.create_all(bind=engine)
    with engine.begin() as connection:
        ensure_daily_sales_index(connection)
    logger.info("Forecasting schema is up to date")


def drop_schema(engine=None) -> None:
    """Drop every forecasting table. Used by tests."""
    from apocore.database import get_engine

    engine = engine or get_engine()
    Base.metadata.drop_all(bind=engine)
