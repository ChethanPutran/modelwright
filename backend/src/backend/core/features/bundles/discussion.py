"""Notes and comments in a bundle (ISS-0290): one item, ``comments:project``, holding every note and comment of the
project, and the import that replays it.

Export: the project's notes and its comments (a deleted comment is carried only while a live reply hangs under it, as
an empty placeholder). Import, per bundled note or comment:

- *Target.* The object it is attached to must exist in the importing project: the project itself (the bundle's project
  becomes this one), a run, model graph or dataset that is there (an object the import just created counts, under its
  new id), a saved pipeline or a model version. A deployment is not carried by bundles, so its notes and comments are
  skipped, and so is anything whose object is missing. Skipped ones are counted in the job summary.
- *Authors.* An author who is a member of the importing project stays the author. Anyone else is kept as a name only:
  the comment shows "<name> (imported)" and no account is linked to it.
- *Notes.* ``keep`` adds notes for objects that have none and leaves the others; ``replace`` overwrites the others.
- *Comments.* Always added, never overwritten: one whose id is already in the project is skipped (importing twice adds
  nothing), one whose id belongs to another project gets a new id. Threads keep their replies, resolved state and times.
- Nothing is notified: an import does not mention or reply to anyone.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from backend.core.features.bundles.service import dataset_store, graph_store
from backend.core.features.collaboration.store import CollaborationStore
from backend.core.features.registry.store import RegistryError, RegistryStore
from backend.core.features.workspace.store import DATA, TRAINING, WorkspaceStore
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.database.base import default_url

IMPORTED_SUFFIX = " (imported)"
IMPORTED_ID = "imported:"


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


async def export_payload(store: CollaborationStore, project_id: str) -> dict[str, Any]:
    """The record of the ``comments:project`` item: ``{"notes": [...], "comments": [...]}``."""
    notes = [
        {k: _iso(v) for k, v in note.items()} for note in await store.notes_of_project(project_id) if note["markdown"]
    ]
    stored = await store.list_comments(project_id)
    live_parents = {c["parent_id"] for c in stored if c["parent_id"] and not c["deleted"]}
    comments = [
        {k: _iso(v) for k, v in c.items() if k != "project_id"}
        for c in stored
        if not c["deleted"] or c["id"] in live_parents
    ]
    return {"notes": notes, "comments": comments}


def _when(value: Any) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class _Targets:
    """Does an object exist in the importing project, under what id; closes the stores it opened."""

    def __init__(self, project_id: str, run_store: RunStore, id_map: dict[tuple[str, str], str]) -> None:
        self.project_id, self.run_store, self.id_map = project_id, run_store, id_map
        self._workspace: WorkspaceStore | None = None
        self._registry: RegistryStore | None = None

    async def close(self) -> None:
        for store in (self._workspace, self._registry):
            if store is not None:
                await store.close()

    async def resolve(self, kind: str, target_id: str) -> str | None:
        """The id the object has in the importing project, or None when it is not there."""
        if kind == "project":
            return self.project_id
        mapped = self.id_map.get((kind, target_id), target_id)
        if kind == "run":
            run = await self.run_store.get(mapped)
            return mapped if run and run.get("project_id") == self.project_id else None
        if kind == "model_graph":
            return mapped if any(g["id"] == mapped for g in graph_store().list(self.project_id)) else None
        if kind == "dataset":
            return mapped if any(d["id"] == mapped for d in dataset_store().list(self.project_id)) else None
        if kind == "pipeline":
            self._workspace = self._workspace or WorkspaceStore(default_url())
            found = [
                d
                for saved in (TRAINING, DATA)
                for d in await self._workspace.list_definitions(self.project_id, kind=saved)
            ]
            return mapped if any(d["id"] == mapped for d in found) else None
        if kind == "model_version":
            name, _, version = mapped.rpartition(":")
            self._registry = self._registry or RegistryStore(default_url())
            try:
                await self._registry.get_version(self.project_id, name, int(version))
            except (RegistryError, ValueError):
                return None
            return mapped
        return None  # deployments are not carried by bundles


def _author(author_id: str | None, name: str | None, members: dict[str, str]) -> tuple[str, str | None]:
    """(id, name) to store: the member as they are, anyone else as an imported name."""
    if author_id and author_id in members:
        return author_id, members[author_id]
    shown = (name or author_id or "Unknown") + IMPORTED_SUFFIX
    return f"{IMPORTED_ID}{author_id or 'unknown'}", shown


def _mentions(refs: list[dict[str, Any]], members: dict[str, str]) -> list[dict[str, Any]]:
    return [r for r in refs if r.get("id") in members]


async def apply(
    record: dict[str, Any],
    replace_notes: bool,
    project_id: str,
    members: dict[str, str],
    run_store: RunStore,
    id_map: dict[tuple[str, str], str],
    summary: list[str],
) -> int:
    """Replay the bundled notes and comments; returns how many were imported. ``summary`` gets what was skipped."""
    store = CollaborationStore(default_url(), migrate=False)
    targets = _Targets(project_id, run_store, id_map)
    imported = skipped = 0
    try:
        for note in record.get("notes") or []:
            tid = await targets.resolve(note["target_kind"], note["target_id"])
            if tid is None:
                skipped += 1
                continue
            if (await store.get_note(project_id, note["target_kind"], tid))["revision"] and not replace_notes:
                skipped += 1
                continue
            by = _author(note.get("updated_by_id"), note.get("updated_by_name"), members)
            await store.put_note(project_id, note["target_kind"], tid, note["markdown"], None, by)
            imported += 1
        own = {c["id"] for c in await store.list_comments(project_id)}
        taken = await store.comment_ids()
        new_ids: dict[str, str] = {}
        comments = sorted(
            record.get("comments") or [], key=lambda c: (c["parent_id"] is not None, str(c["created_at"]))
        )
        for comment in comments:
            if comment["id"] in own:
                skipped += 1
                continue
            tid = await targets.resolve(comment["target_kind"], comment["target_id"])
            parent = new_ids.get(comment["parent_id"], comment["parent_id"]) if comment["parent_id"] else None
            if tid is None or (comment["parent_id"] and comment["parent_id"] not in new_ids and parent not in own):
                skipped += 1
                continue
            new_id = comment["id"] if comment["id"] not in taken else uuid.uuid4().hex[:16]
            new_ids[comment["id"]] = new_id
            author_id, author_name = _author(comment["author_id"], comment.get("author_name"), members)
            resolver = comment.get("resolved_by_id")
            await store.restore_comment(
                project_id,
                {
                    "id": new_id,
                    "target_kind": comment["target_kind"],
                    "target_id": tid,
                    "target_label": comment.get("target_label"),
                    "anchor": comment.get("anchor"),
                    "parent_id": parent,
                    "author_id": author_id,
                    "author_name": author_name,
                    "text": comment["text"],
                    "mentions": _mentions(comment.get("mentions") or [], members),
                    "created_at": _when(comment["created_at"]),
                    "edited_at": _when(comment.get("edited_at")),
                    "resolved_by_id": _author(resolver, comment.get("resolved_by_name"), members)[0]
                    if resolver
                    else None,
                    "resolved_by_name": _author(resolver, comment.get("resolved_by_name"), members)[1]
                    if resolver
                    else None,
                    "resolved_at": _when(comment.get("resolved_at")),
                    "deleted_at": datetime.now(UTC) if comment.get("deleted") else None,
                },
            )
            imported += 1
    finally:
        await targets.close()
        await store.close()
    if skipped:
        summary.append(
            f"{skipped} note(s) or comment(s) were not imported: already in the project, or their object is not here"
        )
    return imported
