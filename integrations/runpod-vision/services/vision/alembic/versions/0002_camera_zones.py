"""Associate zone polygons with a camera."""
from alembic import op
import sqlalchemy as sa

revision = "0002_camera_zones"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if "camera_id" not in {column["name"] for column in sa.inspect(op.get_bind()).get_columns("zones")}:
        op.add_column("zones", sa.Column("camera_id", sa.String(128), nullable=True))


def downgrade() -> None:
    op.drop_column("zones", "camera_id")
