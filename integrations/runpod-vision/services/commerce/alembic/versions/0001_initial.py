"""initial commerce schema

Creates the product catalog, customers, orders and their line items, the
append-only stock ledger, loyalty entries and the audit trail.

The stock ledger is protected by a PostgreSQL trigger that rejects UPDATE and
DELETE, mirroring the triggers the original SQLite ledger used. The trigger
is only installed on PostgreSQL so the migration still applies to SQLite in
the test environment.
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
        "products",
        sa.Column("organization_id", sa.String(length=128), nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("price_paisa", sa.Integer(), nullable=False),
        sa.Column("cost_paisa", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("organization_id", "sku"),
    )

    op.create_table(
        "customers",
        sa.Column("organization_id", sa.String(length=128), nullable=False),
        sa.Column("customer_id", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("organization_id", "customer_id"),
    )

    op.create_table(
        "orders",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("organization_id", sa.String(length=128), nullable=False),
        sa.Column("branch_id", sa.String(length=128), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("customer_id", sa.String(length=128), nullable=True),
        sa.Column("total_paisa", sa.Integer(), nullable=False),
        sa.Column("payment", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("rider", sa.String(length=255), nullable=True),
        sa.Column("proof", sa.String(length=512), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_orders_scope_branch_created",
        "orders",
        ["organization_id", "branch_id", "created_at"],
    )
    op.create_index(
        "ix_orders_scope_branch_status",
        "orders",
        ["organization_id", "branch_id", "status"],
    )

    op.create_table(
        "order_items",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("order_id", sa.String(length=64), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("unit_price_paisa", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["order_id"], ["orders.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("order_id", "position", name="uq_order_items_position"),
    )
    op.create_index("ix_order_items_sku", "order_items", ["sku"])

    op.create_table(
        "stock_movements",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("organization_id", sa.String(length=128), nullable=False),
        sa.Column("branch_id", sa.String(length=128), nullable=False),
        sa.Column("sku", sa.String(length=128), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("reason", sa.String(length=128), nullable=False),
        sa.Column("reference", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "organization_id",
            "branch_id",
            "sku",
            "reference",
            name="uq_stock_movements_reference",
        ),
    )
    op.create_index(
        "ix_stock_movements_scope_sku",
        "stock_movements",
        ["organization_id", "branch_id", "sku"],
    )

    op.create_table(
        "loyalty",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("organization_id", sa.String(length=128), nullable=False),
        sa.Column("customer_id", sa.String(length=128), nullable=False),
        sa.Column("points", sa.Integer(), nullable=False),
        sa.Column("reference", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("reference", name="uq_loyalty_reference"),
    )
    op.create_index(
        "ix_loyalty_scope_customer", "loyalty", ["organization_id", "customer_id"]
    )

    op.create_table(
        "audit",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("organization_id", sa.String(length=128), nullable=False),
        sa.Column("branch_id", sa.String(length=128), nullable=False),
        sa.Column("action", sa.String(length=128), nullable=False),
        sa.Column("reference", sa.String(length=255), nullable=True),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_audit_scope_created", "audit", ["organization_id", "branch_id", "created_at"]
    )

    _install_immutability_trigger()


def _install_immutability_trigger() -> None:
    """Reject UPDATE and DELETE on the stock ledger (PostgreSQL only)."""
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute(
        """
        CREATE OR REPLACE FUNCTION aposira_reject_stock_movement_mutation()
        RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'The stock ledger is append-only; append a correcting movement';
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER no_stock_movement_update
        BEFORE UPDATE ON stock_movements
        FOR EACH ROW EXECUTE FUNCTION aposira_reject_stock_movement_mutation();
        """
    )
    op.execute(
        """
        CREATE TRIGGER no_stock_movement_delete
        BEFORE DELETE ON stock_movements
        FOR EACH ROW EXECUTE FUNCTION aposira_reject_stock_movement_mutation();
        """
    )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TRIGGER IF EXISTS no_stock_movement_delete ON stock_movements;")
        op.execute("DROP TRIGGER IF EXISTS no_stock_movement_update ON stock_movements;")
        op.execute(
            "DROP FUNCTION IF EXISTS aposira_reject_stock_movement_mutation();"
        )
    op.drop_index("ix_audit_scope_created", table_name="audit")
    op.drop_table("audit")
    op.drop_index("ix_loyalty_scope_customer", table_name="loyalty")
    op.drop_table("loyalty")
    op.drop_index("ix_stock_movements_scope_sku", table_name="stock_movements")
    op.drop_table("stock_movements")
    op.drop_index("ix_order_items_sku", table_name="order_items")
    op.drop_table("order_items")
    op.drop_index("ix_orders_scope_branch_status", table_name="orders")
    op.drop_index("ix_orders_scope_branch_created", table_name="orders")
    op.drop_table("orders")
    op.drop_table("customers")
    op.drop_table("products")
