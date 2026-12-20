"""Versions on lineage edges (D22 §6.1, phase 3): the content hash of the input an edge was made from, and the
fingerprint of the step that made it. ``NULL`` for edges stored before this revision and for inputs that were not hashed.

Revision ID: 0026
Revises: 0025
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0026"
down_revision: str | None = "0025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("lineage_edges") as batch:
        batch.add_column(sa.Column("src_sha256", sa.String(64), nullable=True))
        batch.add_column(sa.Column("step_fingerprint", sa.String(64), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("lineage_edges") as batch:
        batch.drop_column("step_fingerprint")
        batch.drop_column("src_sha256")
