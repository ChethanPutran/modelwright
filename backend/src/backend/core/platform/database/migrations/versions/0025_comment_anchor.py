"""Model graph node comments move into the generic comment store (ISS-0292).

Adds ``comments.anchor`` (the node uid a comment is pinned to) and copies every ``comments.json`` of the model graph
store into ``comments`` with ``target_kind = 'model_graph'``: a thread becomes a top-level comment and each reply a
reply under it, with the same ids, authors, times and resolved state. A copied file is renamed to
``comments.json.migrated`` (kept, not deleted), so running the migration again copies nothing twice.

Revision ID: 0025
Revises: 0024
Create Date: 2026-12-20
"""

import json
import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "0025"
down_revision: str | None = "0024"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

logger = logging.getLogger("alembic.runtime.migration")

LEGACY_FILE = "comments.json"
MIGRATED_FILE = "comments.json.migrated"
DEFAULT_PROJECT = "default"

comments = sa.table(
    "comments",
    sa.column("id", sa.String),
    sa.column("project_id", sa.String),
    sa.column("target_kind", sa.String),
    sa.column("target_id", sa.String),
    sa.column("target_label", sa.String),
    sa.column("anchor", sa.String),
    sa.column("parent_id", sa.String),
    sa.column("author_id", sa.String),
    sa.column("author_name", sa.String),
    sa.column("text", sa.Text),
    sa.column("mentions", sa.JSON),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("edited_at", sa.DateTime(timezone=True)),
    sa.column("resolved_by_id", sa.String),
    sa.column("resolved_by_name", sa.String),
    sa.column("resolved_at", sa.DateTime(timezone=True)),
    sa.column("deleted_at", sa.DateTime(timezone=True)),
)


def _when(value: Any) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _initials(name: str) -> str:
    words = [w for w in re.split(r"\s+", name.strip()) if w]
    if len(words) > 1:
        return (words[0][0] + words[-1][0]).upper()
    return (words[0][:2] if words else "?").upper()


def _rows(graph_id: str, graph_name: str, project_id: str, threads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    people: dict[str, str] = {}
    for thread in threads:
        for person in [thread["author"], *(r["author"] for r in thread.get("replies", []))]:
            people.setdefault(person["id"], person["name"])

    def refs(ids: list[str]) -> list[dict[str, str]]:
        return [{"id": i, "name": people.get(i, i), "initials": _initials(people.get(i, i))} for i in ids]

    rows: list[dict[str, Any]] = []
    for thread in threads:
        base = {
            "target_kind": "model_graph",
            "target_id": graph_id,
            "target_label": graph_name,
            "project_id": thread.get("project_id") or project_id,
            "edited_at": None,
            "deleted_at": None,
        }
        resolved_by = thread.get("resolved_by") or {}
        rows.append(
            {
                **base,
                "id": thread["id"],
                "anchor": thread["node_uid"],
                "parent_id": None,
                "author_id": thread["author"]["id"],
                "author_name": thread["author"]["name"],
                "text": thread["text"],
                "mentions": refs(thread.get("mentions", [])),
                "created_at": _when(thread["created_at"]),
                "resolved_by_id": resolved_by.get("id"),
                "resolved_by_name": resolved_by.get("name"),
                "resolved_at": _when(thread.get("resolved_at")),
            }
        )
        for reply in thread.get("replies", []):
            rows.append(
                {
                    **base,
                    "id": reply["id"],
                    "anchor": thread["node_uid"],
                    "parent_id": thread["id"],
                    "author_id": reply["author"]["id"],
                    "author_name": reply["author"]["name"],
                    "text": reply["text"],
                    "mentions": refs(reply.get("mentions", [])),
                    "created_at": _when(reply["created_at"]),
                    "resolved_by_id": None,
                    "resolved_by_name": None,
                    "resolved_at": None,
                }
            )
    return rows


def _graph_root() -> Path:
    from backend.core.platform.config import settings

    return Path(settings.MODEL_STORAGE_PATH) / "graphs"


def _copy_legacy_files() -> None:
    root = _graph_root()
    if not root.is_dir():
        return
    bind = op.get_bind()
    for file in sorted(root.glob(f"*/{LEGACY_FILE}")):
        graph_dir = file.parent
        try:
            threads = json.loads(file.read_text())
            meta = json.loads((graph_dir / "meta.json").read_text()) if (graph_dir / "meta.json").exists() else {}
            rows = _rows(
                graph_dir.name,
                str(meta.get("name") or graph_dir.name),
                meta.get("project_id") or DEFAULT_PROJECT,
                threads,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Model graph comments %s were not migrated: %s", file, exc)
            continue
        have = {r[0] for r in bind.execute(sa.select(comments.c.id).where(comments.c.target_id == graph_dir.name))}
        fresh = [r for r in rows if r["id"] not in have]
        if fresh:
            op.bulk_insert(comments, fresh)
        file.rename(graph_dir / MIGRATED_FILE)
        logger.info("Moved %d comment(s) of model graph %s into the comments table", len(fresh), graph_dir.name)


def upgrade() -> None:
    with op.batch_alter_table("comments") as batch:
        batch.add_column(sa.Column("anchor", sa.String(255), nullable=True))
    _copy_legacy_files()


def downgrade() -> None:
    with op.batch_alter_table("comments") as batch:
        batch.drop_column("anchor")
