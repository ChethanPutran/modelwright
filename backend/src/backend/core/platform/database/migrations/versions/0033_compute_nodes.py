"""Compute nodes and their units (D23 §4): the machines that run workers and the worker plan of each.

Revision ID: 0033
Revises: 0032
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0033"
down_revision: str | None = "0032"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "compute_nodes",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("host", sa.String(255), nullable=True),
        sa.Column("user", sa.String(64), nullable=True),
        sa.Column("provider", sa.String(64), nullable=True),
        sa.Column("runtime", sa.String(16), nullable=False),
        sa.Column("allow_gpu_sharing", sa.Boolean, nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("gpus", sa.JSON, nullable=False),
        sa.Column("plan_version", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "compute_units",
        sa.Column("id", sa.String(100), primary_key=True),
        sa.Column(
            "node_id", sa.String(64), sa.ForeignKey("compute_nodes.id", ondelete="CASCADE"), nullable=False, index=True
        ),
        sa.Column("name", sa.String(32), nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("spec", sa.JSON, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("compute_units")
    op.drop_table("compute_nodes")
