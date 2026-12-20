"""Every saved revision of a pipeline definition, so a run or a canvas stage can name a revision (D22 §5, §7.1).

The current revision of each existing definition is copied in, so it can be pinned too; earlier ones were not kept.

Revision ID: 0028
Revises: 0027
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0028"
down_revision: str | None = "0027"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "pipeline_definition_revisions",
        sa.Column("definition_id", sa.String(32), primary_key=True),
        sa.Column("revision", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("document", sa.JSON, nullable=False),
        sa.Column("saved_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.execute(
        "INSERT INTO pipeline_definition_revisions (definition_id, revision, name, document, saved_at) "
        "SELECT id, revision, name, document, updated_at FROM pipeline_definitions"
    )


def downgrade() -> None:
    op.drop_table("pipeline_definition_revisions")
