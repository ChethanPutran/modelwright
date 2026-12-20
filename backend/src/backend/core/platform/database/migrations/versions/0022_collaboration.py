"""Comments, notes and stored notifications (ISS-0277, ISS-0230): a comment thread on any project object, one markdown
note per object, and the notifications that cannot be derived from other tables (mentions, replies, new members).

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0022"
down_revision: str | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "comments",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column("target_kind", sa.String(24), nullable=False),
        sa.Column("target_id", sa.String(255), nullable=False),
        sa.Column("target_label", sa.String(255), nullable=True),
        sa.Column("parent_id", sa.String(32), nullable=True),
        sa.Column("author_id", sa.String(255), nullable=False),
        sa.Column("author_name", sa.String(255), nullable=True),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("mentions", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("edited_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolved_by_id", sa.String(255), nullable=True),
        sa.Column("resolved_by_name", sa.String(255), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_comments_target", "comments", ["project_id", "target_kind", "target_id"])
    op.create_table(
        "notes",
        sa.Column("project_id", sa.String(64), primary_key=True),
        sa.Column("target_kind", sa.String(24), primary_key=True),
        sa.Column("target_id", sa.String(255), primary_key=True),
        sa.Column("markdown", sa.Text, nullable=False),
        sa.Column("revision", sa.Integer, nullable=False),
        sa.Column("updated_by_id", sa.String(255), nullable=True),
        sa.Column("updated_by_name", sa.String(255), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "notifications",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("project_id", sa.String(64), nullable=False, index=True),
        sa.Column("user_id", sa.String(255), nullable=False, index=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("category", sa.String(16), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("actor_id", sa.String(255), nullable=True),
        sa.Column("actor_name", sa.String(255), nullable=True),
        sa.Column("target_kind", sa.String(24), nullable=False),
        sa.Column("target_id", sa.String(255), nullable=False),
        sa.Column("target_label", sa.String(255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("notifications")
    op.drop_table("notes")
    op.drop_index("ix_comments_target", table_name="comments")
    op.drop_table("comments")
