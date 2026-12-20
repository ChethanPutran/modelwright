"""A rotation policy per secret (ISS-0320): ``secrets.rotation_policy_days``; empty follows SECRET_ROTATION_DAYS.

Revision ID: 0024
Revises: 0023
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0024"
down_revision: str | None = "0023"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("secrets") as batch:
        batch.add_column(sa.Column("rotation_policy_days", sa.Integer, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("secrets") as batch:
        batch.drop_column("rotation_policy_days")
