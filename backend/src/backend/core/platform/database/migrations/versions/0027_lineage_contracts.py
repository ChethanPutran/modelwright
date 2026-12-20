"""Contracts on lineage edges (D22 §6.2, phase 4): the contract (columns, classes or vocabulary) the input had when the
step ran, so a later change can be classified as breaking or compatible. ``NULL`` for older edges and unread inputs.

Revision ID: 0027
Revises: 0026
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0027"
down_revision: str | None = "0026"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("lineage_edges") as batch:
        batch.add_column(sa.Column("src_contract", sa.JSON, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("lineage_edges") as batch:
        batch.drop_column("src_contract")
