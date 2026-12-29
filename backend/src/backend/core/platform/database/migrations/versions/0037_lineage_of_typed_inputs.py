"""Lineage of inputs named by path (ISS-0673): adds the edges stored runs miss, from their snapshots, and
removes those that said an evaluation made the model it only read.

Revision ID: 0037
Revises: 0036
Create Date: 2026-12-29
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "0037"
down_revision: str | None = "0036"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KEY = ("execution_id", "node_id", "src_uri", "dst_uri", "relation")


def upgrade() -> None:
    from backend.core.pipeline.engine.run_store import step_input_contracts, step_input_hashes, step_lineage

    bind = op.get_bind()
    edges = sa.table(
        "lineage_edges",
        *(sa.column(c) for c in (*KEY, "src_kind", "dst_kind", "src_sha256", "step_fingerprint")),
        sa.column("src_contract", sa.JSON),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    bind.execute(sa.delete(edges).where(edges.c.relation == "evaluated_on", edges.c.dst_kind == "model"))
    now = datetime.now(UTC)
    known = {tuple(row) for row in bind.execute(sa.select(*(edges.c[c] for c in KEY)))}
    rows: list[dict[str, Any]] = []
    for execution_id, snapshot in bind.execute(sa.text("select execution_id, snapshot from pipeline_runs")):
        data = json.loads(snapshot) if isinstance(snapshot, str) else snapshot or {}
        for step in data.get("steps") or []:
            if step.get("status") != "completed" or not step.get("node_id"):
                continue
            node_id = str(step["node_id"])[:128]
            hashes, contracts = step_input_hashes(step), step_input_contracts(step)
            for src_kind, src, dst_kind, dst, relation in step_lineage(step):
                key = (execution_id, node_id, src, dst, relation)
                if key in known:
                    continue
                known.add(key)
                rows.append(
                    {
                        **dict(zip(KEY, key, strict=True)),
                        "src_kind": src_kind,
                        "dst_kind": dst_kind,
                        "src_sha256": hashes.get(src),
                        "src_contract": contracts.get(src),
                        "step_fingerprint": step.get("fingerprint"),
                        "created_at": now,
                    }
                )
    if rows:
        op.bulk_insert(edges, rows)


def downgrade() -> None:
    """The added edges are true of the runs they belong to, so they stay; the removed ones were wrong."""
