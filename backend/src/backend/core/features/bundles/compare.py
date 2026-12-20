"""How each item of an uploaded bundle relates to what the target project already has (the import preview).

Statuses (``BundleImportItem.status``):

- ``new``: nothing in the project matches;
- ``identical``: the project has the same content (graph revision, dataset files, run record);
- ``exists_other_version``: the project has another version of it (a graph with that id, or whose history holds the
  bundled revision; a dataset of that name and kind; the same run record changed);
- ``name_clash``: something unrelated has the name (a different graph or another kind of dataset), or the run id is
  taken in another project.

Each status has a default resolution: ``rename`` for a clash, ``keep`` otherwise (keep = keep what the project has and
import only what it lacks; see ``importer``). Blocking (hashes dataset files): call from a thread.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from backend.core.features.bundles.archive import FILES_DIR, Manifest, ManifestItem

CHUNK_BYTES = 1 << 20
DEFAULT_RESOLUTION = {"new": "keep", "identical": "keep", "exists_other_version": "keep", "name_clash": "rename"}


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(meta: dict[str, Any]) -> set[tuple[str, str]]:
    """(relative path, SHA-256) of a stored dataset's files, relative the way an export writes them."""
    path = Path(str(meta.get("path") or ""))
    if path.is_file():
        return {(path.name, _file_digest(path))}
    if path.is_dir():
        return {(p.relative_to(path).as_posix(), _file_digest(p)) for p in path.rglob("*") if p.is_file()}
    return set()


def _bundled_fingerprint(item: ManifestItem) -> set[tuple[str, str]]:
    prefix = f"{item.base}/{FILES_DIR}/"
    return {(f.path[len(prefix) :], f.sha256) for f in item.data_files()}


def _graph_label(summary: dict[str, Any]) -> str:
    return f"{summary['name']} · rev {summary['revision_count']}"


def _graph_status(record: dict[str, Any], graphs: list[dict[str, Any]]) -> tuple[str, str | None]:
    revision = record.get("revision")
    same_id = next((g for g in graphs if g["id"] == record.get("id")), None)
    graph = same_id or next((g for g in graphs if g["name"] == record.get("name")), None)
    if graph is None:
        return "new", None
    if graph["revision"] == revision:
        return "identical", _graph_label(graph)
    if same_id or revision in graph.get("revision_hashes", ()):
        return "exists_other_version", _graph_label(graph)
    return "name_clash", _graph_label(graph)


def _dataset_status(
    item: ManifestItem, record: dict[str, Any], datasets: list[dict[str, Any]]
) -> tuple[str, str | None]:
    same_name = [d for d in datasets if d.get("name") == record.get("name")]
    if not same_name:
        return "new", None
    latest = same_name[0]  # the store lists newest first
    label = f"{latest.get('name')}@{latest.get('version')}"
    if any(d.get("kind") != record.get("kind") for d in same_name):
        return "name_clash", label
    bundled = _bundled_fingerprint(item)
    if bundled:
        for dataset in same_name:
            if int(dataset.get("size_bytes") or -1) == int(record.get("size_bytes") or -2):
                if dataset_fingerprint(dataset) == bundled:
                    return "identical", f"{dataset.get('name')}@{dataset.get('version')}"
    return "exists_other_version", label


def _run_label(run: dict[str, Any]) -> str:
    number = run.get("run_number")
    name = run.get("pipeline_name") or "run"
    return f"Run #{number} · {name}" if number else f"{name} · {str(run.get('execution_id'))[:8]}"


def _run_status(record: dict[str, Any], existing: dict[str, Any] | None, project_id: str) -> tuple[str, str | None]:
    if existing is None:
        return "new", None
    if existing.get("project_id") != project_id:
        return "name_clash", "a run in another project"

    def _comparable(run: dict[str, Any]) -> str:
        keep = ("status", "started_at", "ended_at", "steps")
        return json.dumps({k: run.get(k) for k in keep}, sort_keys=True, default=str)

    status = "identical" if _comparable(existing) == _comparable(record) else "exists_other_version"
    return status, _run_label(existing)


def preview_items(
    manifest: Manifest,
    records: dict[str, dict[str, Any]],
    project_id: str,
    graphs: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
    runs: dict[str, dict[str, Any] | None],
    discussion: tuple[int, int] = (0, 0),
) -> list[dict[str, Any]]:
    """The BundleImportItem list. ``graphs`` are the project's graph summaries with ``revision_hashes``; ``datasets``
    its dataset metadata (newest first, with ``version``); ``runs`` the stored run (any project) per bundled run id;
    ``discussion`` the (notes, comments) the project already has."""
    items = []
    for item in manifest.items:
        record = records[item.key]
        if item.kind == "model_graph":
            status, existing = _graph_status(record, graphs)
        elif item.kind == "dataset_version":
            status, existing = _dataset_status(item, record, datasets)
        elif item.kind == "comments":
            status, existing = (
                ("exists_other_version", f"{discussion[0]} note(s), {discussion[1]} comment(s)")
                if any(discussion)
                else ("new", None)
            )
        else:
            status, existing = _run_status(record, runs.get(item.key.split(":", 1)[1]), project_id)
        label = item.label + (" (metadata only)" if item.kind == "dataset_version" and not item.data_files() else "")
        items.append(
            {
                "key": item.key,
                "kind": item.kind,
                "label": label,
                "status": status,
                "existing_label": existing,
                "default_resolution": DEFAULT_RESOLUTION[status],
            }
        )
    return items
