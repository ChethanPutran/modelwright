"""A sweep can run a saved pipeline with the search parameters overlaid on its training step (D22 §4.5).

Revision ID: 0029
Revises: 0028
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0029"
down_revision: str | None = "0028"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("sweeps") as batch:
        batch.add_column(sa.Column("pipeline_id", sa.String(32), nullable=True))
        batch.add_column(sa.Column("pipeline_revision", sa.Integer, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("sweeps") as batch:
        batch.drop_column("pipeline_revision")
        batch.drop_column("pipeline_id")
