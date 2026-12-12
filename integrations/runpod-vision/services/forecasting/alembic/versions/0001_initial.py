"""initial forecasting schema

Creates the stores, products, sales, forecasts, inventory_recommendations,
model_metrics and alerts tables. These replace the SQLite schema the
original forecasting service used.
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "stores",
        sa.Column("store_id", sa.String(length=128), nullable=False),
        sa.Column("store_name", sa.String(length=255), nullable=False),
        sa.Column("city", sa.String(length=128), nullable=True),
        sa.Column("area", sa.String(length=128), nullable=True),
        sa.Column("store_type", sa.String(length=64), nullable=True),
        sa.Column("size_sqft", sa.Integer(), nullable=True),
        sa.Column("opening_date", sa.String(length=32), nullable=True),
        sa.PrimaryKeyConstraint("store_id"),
    )

    op.create_table(
        "products",
        sa.Column("sku_id", sa.String(length=128), nullable=False),
        sa.Column("product_name", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=True),
        sa.Column("subcategory", sa.String(length=128), nullable=True),
        sa.Column("unit_cost", sa.Numeric(18, 4), nullable=True),
        sa.Column("unit_price", sa.Numeric(18, 4), nullable=True),
        sa.Column("supplier", sa.String(length=255), nullable=True),
        sa.Column("lead_time_days", sa.Integer(), nullable=True),
        sa.Column("min_order_qty", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("sku_id"),
    )

    op.create_table(
        "sales",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("store_id", sa.String(length=128), nullable=False),
        sa.Column("sales_qty", sa.Integer(), nullable=False),
        sa.Column("unit_price", sa.Numeric(18, 4), nullable=True),
        sa.Column("promotion_flag", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_sales_store_sku_date", "sales", ["store_id", "sku", "date"])

    op.create_table(
        "forecasts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("store_id", sa.String(length=128), nullable=False),
        sa.Column("forecast_date", sa.Date(), nullable=False),
        sa.Column("horizon_days", sa.Integer(), nullable=False),
        sa.Column("predicted_qty", sa.Numeric(18, 4), nullable=False),
        sa.Column("lower_bound", sa.Numeric(18, 4), nullable=True),
        sa.Column("upper_bound", sa.Numeric(18, 4), nullable=True),
        sa.Column("model_type", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_forecasts_store_sku_date", "forecasts", ["store_id", "sku", "forecast_date"]
    )

    op.create_table(
        "inventory_recommendations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("store_id", sa.String(length=128), nullable=False),
        sa.Column("eoq", sa.Numeric(18, 4), nullable=True),
        sa.Column("safety_stock", sa.Numeric(18, 4), nullable=True),
        sa.Column("reorder_point", sa.Numeric(18, 4), nullable=True),
        sa.Column("service_level", sa.Numeric(6, 5), nullable=True),
        sa.Column("last_updated", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "model_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_type", sa.String(length=64), nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=True),
        sa.Column("store_id", sa.String(length=128), nullable=True),
        sa.Column("metric_name", sa.String(length=128), nullable=False),
        sa.Column("metric_value", sa.Numeric(18, 6), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("store_id", sa.String(length=128), nullable=False),
        sa.Column("alert_type", sa.String(length=64), nullable=False),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("severity", sa.String(length=32), nullable=True),
        sa.Column("is_resolved", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_alerts_resolved", "alerts", ["is_resolved", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_alerts_resolved", table_name="alerts")
    op.drop_table("alerts")
    op.drop_table("model_metrics")
    op.drop_table("inventory_recommendations")
    op.drop_index("ix_forecasts_store_sku_date", table_name="forecasts")
    op.drop_table("forecasts")
    op.drop_index("ix_sales_store_sku_date", table_name="sales")
    op.drop_table("sales")
    op.drop_table("products")
    op.drop_table("stores")
