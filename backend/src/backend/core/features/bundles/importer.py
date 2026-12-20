"""Applying a previewed bundle import: each item with its resolution (``keep``, ``replace`` or ``rename``).

=====================  ===========================  ============================================  =================
status                 keep                         replace                                       rename
=====================  ===========================  ============================================  =================
new                    import                       import                                        import, new name
identical              skip                         skip                                          import, new name
exists_other_version   skip (keep the project's)    graph: new revision of it; dataset: next      import, new name
                                                    version of the name; run: overwrite the record
name_clash             skip                         graph: new revision of the clashing graph;    import, new name
                                                    dataset and run: refused (not the same thing)
=====================  ===========================  ============================================  =================

Notes and comments are one item (``comments``): see ``discussion``; ``rename`` does not apply to it.
A dataset carried as metadata only has no files, so it cannot be imported (the item is skipped with that reason).
An item that fails is reported and the others still apply. Blocking file work: run from the import job's thread.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.features.bundles import discussion
from backend.core.features.bundles.archive import ManifestItem, extract_files
from backend.core.features.bundles.service import dataset_store, graph_store
from backend.core.pipeline.engine.run_store import RunStore

logger = logging.getLogger(__name__)

Resolution = Literal["keep", "replace", "rename"]
Outcome = Literal["imported", "skipped"]
RENAME_SUFFIX = "-imported"
RUN_KEYS_DROPPED = ("stored", "control")


class ImportItemError(ValueError):
    """One item cannot be applied as asked (the message says why and what to choose instead)."""


@dataclass
class ApplyTarget:
    """Where items go: the project, who imports, the uploaded file and a scratch folder for unpacked files."""

    project_id: str
    author: dict[str, str]
    bundle_path: Path
    work_dir: Path
    run_store: RunStore
    notes: list[str] = field(default_factory=list)
    members: dict[str, str] = field(default_factory=dict)  # the project's people, id -> name
    id_map: dict[tuple[str, str], str] = field(default_factory=dict)  # (kind, bundled id) -> id in this project


def default_new_name(kind: str, record: dict[str, Any]) -> str:
    """The name ``rename`` uses when the request gives none."""
    if kind == "model_graph":
        return f"{record.get('name') or 'model'}{RENAME_SUFFIX}"
    if kind == "dataset_version":
        name = Path(str(record.get("name") or "dataset"))
        return f"{name.stem}{RENAME_SUFFIX}{name.suffix}"
    return f"{record.get('pipeline_name') or 'run'} (imported)"


def _graph(
    item: ManifestItem, record: dict[str, Any], status: str, resolution: Resolution, name: str, target: ApplyTarget
) -> Outcome:
    try:
        package = ModelPackage.model_validate(record.get("package") or {})
    except ValidationError as exc:
        raise ImportItemError(
            f"{item.label}: the bundled graph is not a valid model package ({exc.error_count()} error(s))"
        ) from exc
    store = graph_store()
    graphs = store.list(target.project_id)
    existing = next((g for g in graphs if g["id"] == record.get("id")), None) or next(
        (g for g in graphs if g["name"] == record.get("name")), None
    )
    bundled_id = str(record.get("id"))
    if resolution == "rename":
        created = store.create(package.model_copy(update={"name": name}), target.project_id, target.author)
        target.id_map[("model_graph", bundled_id)] = created["id"]
        return "imported"
    if status == "new":
        created = store.create(package, target.project_id, target.author)
        target.id_map[("model_graph", bundled_id)] = created["id"]
        return "imported"
    if existing is not None:
        target.id_map[("model_graph", bundled_id)] = existing["id"]
    if resolution == "keep" or status == "identical":
        return "skipped"
    if existing is None:
        raise ImportItemError(f"{item.label}: the graph to replace is no longer in the project")
    store.save(existing["id"], package.model_copy(update={"name": existing["name"]}), target.author)
    return "imported"


def _dataset(
    item: ManifestItem, record: dict[str, Any], status: str, resolution: Resolution, name: str, target: ApplyTarget
) -> Outcome:
    if resolution == "keep" and status != "new":
        return "skipped"
    if resolution == "replace" and status == "identical":
        return "skipped"
    if resolution == "replace" and status == "name_clash":
        raise ImportItemError(f"{item.label}: a dataset of another kind has this name; choose rename")
    if not item.data_files():
        target.notes.append(f"{item.label}: carried as metadata only, so there is no data to import")
        return "skipped"
    scratch = target.work_dir / uuid.uuid4().hex[:12]
    scratch.mkdir(parents=True)
    source = extract_files(target.bundle_path, item, scratch)
    if source is None:  # data_files() was checked above
        return "skipped"
    adopted = dataset_store().adopt(
        name if resolution == "rename" else str(record.get("name") or name), source, target.project_id
    )
    if adopted.get("id"):
        target.id_map[("dataset", str(record.get("id")))] = str(adopted["id"])
    return "imported"


async def _run(
    item: ManifestItem, record: dict[str, Any], status: str, resolution: Resolution, name: str, target: ApplyTarget
) -> Outcome:
    if resolution == "keep" and status != "new":
        return "skipped"
    if resolution == "replace" and status == "identical":
        return "skipped"
    if resolution == "replace" and status == "name_clash":
        raise ImportItemError(f"{item.label}: the run id belongs to a run of another project; choose rename")
    snapshot = {k: v for k, v in record.items() if k not in RUN_KEYS_DROPPED}
    snapshot["project_id"] = target.project_id
    store = target.run_store
    if resolution == "rename":
        snapshot["execution_id"] = str(uuid.uuid4())
        snapshot["pipeline_name"] = name
        target.id_map[("run", str(record.get("execution_id")))] = snapshot["execution_id"]
    if resolution == "rename" or status == "new":
        snapshot["run_number"] = await store.max_run_number(target.project_id) + 1
    else:
        existing = await store.get(str(snapshot.get("execution_id")))
        snapshot["run_number"] = (existing or {}).get("run_number")
    await store.save(snapshot)
    return "imported"


async def _discussion(
    item: ManifestItem, record: dict[str, Any], resolution: Resolution, target: ApplyTarget
) -> Outcome:
    if resolution == "rename":
        raise ImportItemError(f"{item.label}: notes and comments have no name to change; choose keep or replace")
    count = await discussion.apply(
        record,
        resolution == "replace",
        target.project_id,
        target.members,
        target.run_store,
        target.id_map,
        target.notes,
    )
    return "imported" if count else "skipped"


async def apply_item(
    item: ManifestItem,
    record: dict[str, Any],
    status: str,
    resolution: Resolution,
    new_name: str | None,
    target: ApplyTarget,
) -> Outcome:
    """Apply one item; raises ImportItemError when the resolution cannot be honoured."""
    name = (new_name or "").strip() or default_new_name(item.kind, record)
    if item.kind == "comments":
        return await _discussion(item, record, resolution, target)
    if item.kind == "model_graph":
        return _graph(item, record, status, resolution, name, target)
    if item.kind == "dataset_version":
        return _dataset(item, record, status, resolution, name, target)
    return await _run(item, record, status, resolution, name, target)
