"""Make daily sales ingestion idempotent, keeping each key's latest snapshot."""
from alembic import op
from app.db import ensure_daily_sales_index

revision = "0002_daily_sales"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    ensure_daily_sales_index(op.get_bind())


def downgrade():
    op.drop_index("uq_sales_daily", table_name="sales")
