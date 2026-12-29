"""Where and when each step ran (D28 §4.3): the machine, compute unit, start and end of every stored step, for the
history of a machine. Filled from each run's snapshot; steps that recorded no placement keep a null machine.

Revision ID: 0038
Revises: 0037
Create Date: 2026-12-29
"""

import json
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0038"
down_revision: str | None = "0037"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ("machine_id", "unit_id", "started_at", "ended_at")
BATCH = 200


def upgrade() -> None:
    from backend.core.pipeline.engine.run_store import step_placement_columns

    with op.batch_alter_table("pipeline_steps") as batch:
        batch.add_column(sa.Column("machine_id", sa.String(255), nullable=True))
        batch.add_column(sa.Column("unit_id", sa.String(255), nullable=True))
        batch.add_column(sa.Column("started_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True))
        batch.create_index("ix_pipeline_steps_machine_ended", ["machine_id", "ended_at"])

    bind = op.get_bind()
    steps = sa.table(
        "pipeline_steps",
        sa.column("execution_id"),
        sa.column("node_id"),
        sa.column("machine_id"),
        sa.column("unit_id"),
        sa.column("started_at", sa.DateTime(timezone=True)),
        sa.column("ended_at", sa.DateTime(timezone=True)),
    )
    update = (
        sa.update(steps)
        .where(steps.c.execution_id == sa.bindparam("e_id"), steps.c.node_id == sa.bindparam("n_id"))
        .values({c: sa.bindparam(c) for c in COLUMNS})
    )
    last = ""
    while True:  # in batches of runs, so a large history is not held in memory at once
        page = bind.execute(
            sa.text(
                "select execution_id, snapshot from pipeline_runs where execution_id > :last "
                "order by execution_id limit :n"
            ),
            {"last": last, "n": BATCH},
        ).all()
        if not page:
            break
        rows = []
        for execution_id, snapshot in page:
            data = json.loads(snapshot) if isinstance(snapshot, str) else snapshot or {}
            for step in data.get("steps") or []:
                if step.get("node_id"):
                    rows.append(
                        {"e_id": execution_id, "n_id": str(step["node_id"])[:128], **step_placement_columns(step)}
                    )
        if rows:
            bind.execute(update, rows)
        last = page[-1][0]


def downgrade() -> None:
    with op.batch_alter_table("pipeline_steps") as batch:
        batch.drop_index("ix_pipeline_steps_machine_ended")
        for column in reversed(COLUMNS):
            batch.drop_column(column)
