"""Machine registration as access control (ISS-0186): revocation and the sealed per-machine signing key.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-19
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("machine_registrations") as batch:
        batch.add_column(sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("worker_key", sa.JSON, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("machine_registrations") as batch:
        batch.drop_column("worker_key")
        batch.drop_column("revoked_at")
