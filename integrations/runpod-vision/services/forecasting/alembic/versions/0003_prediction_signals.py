"""Persist prediction diagnostics and attributed external signal caches."""
from alembic import op
from app.models import ExternalSnapshot, ForecastRun

revision = "0003_prediction_signals"
down_revision = "0002_daily_sales"
branch_labels = None
depends_on = None

def upgrade():
    ExternalSnapshot.__table__.create(op.get_bind(), checkfirst=True)
    ForecastRun.__table__.create(op.get_bind(), checkfirst=True)

def downgrade():
    ForecastRun.__table__.drop(op.get_bind(), checkfirst=True)
    ExternalSnapshot.__table__.drop(op.get_bind(), checkfirst=True)
