"""The Artifacts screen's column view: counts per category, one category's artifacts, one artifact and one file.

Everything comes from what the run store recorded (``run_artifacts``, step rows, ``lineage_edges``) and, for files,
from the output folder on this machine. Callers pass the project; a path a request names is only opened after the
store confirms one of the project's runs recorded it (``RunStore.artifact_uri``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from backend.core.pipeline.engine.run_store import CATEGORY_LABELS, RunStore, artifact_label

logger = logging.getLogger(__name__)

# The run store says "data" where the screen's categories say "dataset".
CATEGORY_NAMES = {"data": "dataset"}
STORE_CATEGORIES = {v: k for k, v in CATEGORY_NAMES.items()}
DISPLAY_ORDER = ("dataset", "tokenizer", "model", "checkpoint", "predictions", "report", "model_graph", "endpoint")
KIND_LABELS = {
    "dataset": "Dataset",
    "tokenizer": "Tokenizer",
    "model": "Model",
    "checkpoint": "Checkpoint",
    "predictions": "Predictions",
    "report": "Report",
    "model_graph": "Graph package",
    "endpoint": "Endpoint",
}
STEP_STATUS = {
    "pending": "running",
    "running": "running",
    "retrying": "running",
    "completed": "succeeded",
    "failed": "failed",
    "cancelled": "stopped",
    "skipped": "stopped",
}
ENTRY_SCAN_LIMIT = 1000
MAX_LISTED_FILES = 200
PREVIEW_CHARS = 4000
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".tsv", ".jsonl", ".py", ".yaml", ".yml", ".log", ".cfg", ".ini"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}


class ArtifactNotFoundError(LookupError):
    """No artifact (or file of it) with that path in the project's runs."""


def contract_category(category: str) -> str:
    return CATEGORY_NAMES.get(category, category)


def short_name(uri: str) -> str:
    """The output folder and its parent ('training/12'); URLs and graph ids keep their last part."""
    if "://" in uri or uri.startswith("graph:"):
        return artifact_label(uri)
    parts = [p for p in uri.rstrip("/").split("/") if p]
    return "/".join(parts[-2:]) if parts else uri


def _entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "uri": row["uri"],
        "name": short_name(row["uri"]),
        "category": contract_category(row["category"]),
        "status": STEP_STATUS.get(str(row["step_status"]), "running"),
        "tag": row.get("tag"),
        "execution_id": row["execution_id"],
        "run_number": row.get("run_number"),
        "created_at": row["started_at"],
    }


async def summary(run_store: RunStore, project_id: str, project_name: str) -> dict[str, Any]:
    counts = {contract_category(k): v for k, v in (await run_store.artifact_counts(project_id)).items()}
    categories = [
        {"category": c, "label": CATEGORY_LABELS[STORE_CATEGORIES.get(c, c)], "count": counts[c]}
        for c in DISPLAY_ORDER
        if counts.get(c)
    ]
    return {"total": sum(c["count"] for c in categories), "project_name": project_name, "categories": categories}


async def entries(run_store: RunStore, project_id: str, category: str, query: str | None) -> list[dict[str, Any]]:
    """One category's artifacts, newest first, each path once; ``query`` matches path, step or run number."""
    wanted = STORE_CATEGORIES.get(category, category)
    seen: set[str] = set()
    out = []
    needle = (query or "").strip().lower()
    for row in await run_store.artifacts(None, ENTRY_SCAN_LIMIT, project_id):
        if row["category"] != wanted or row["uri"] in seen:
            continue
        seen.add(row["uri"])
        haystack = f"{row['uri']} {row['step_name']} {row.get('run_number') or ''}".lower()
        if needle and needle not in haystack:
            continue
        out.append(_entry(row))
    return out


def _inside_roots(path: str) -> bool:
    """Outputs are written under the runtime folder (ISS-0043); a stored path resolving elsewhere is never read."""
    from backend.core.pipeline.engine.artifact_resolver import allowed_input_roots

    real = os.path.realpath(path)
    return any(real == str(r) or real.startswith(str(r).rstrip(os.sep) + os.sep) for r in allowed_input_roots())


def _files(path: Path) -> list[dict[str, Any]]:
    from backend.core.platform.storage.sizes import folder_size

    if not path.is_dir() or not _inside_roots(str(path)):
        return []
    children = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name))[:MAX_LISTED_FILES]
    return [
        {"name": child.name, "size_bytes": folder_size(child) or 0, "is_dir": child.is_dir()}
        for child in children
        if not child.is_symlink()
    ]


def _nearest_inputs(lineage: dict[str, Any], uri: str) -> list[str]:
    """Inputs of ``uri``, nearest first (breadth first over the upstream edges)."""
    order: list[str] = []
    frontier = [uri]
    seen = {uri}
    while frontier:
        nxt = []
        for dst in frontier:
            for edge in lineage["edges"]:
                if edge["dst"] == dst and edge["src"] not in seen:
                    seen.add(edge["src"])
                    order.append(edge["src"])
                    nxt.append(edge["src"])
        frontier = nxt
    return order


async def overview(run_store: RunStore, project_id: str, uri: str) -> dict[str, Any]:
    steps = await run_store.artifact_steps(uri, project_id)
    if not steps:
        raise ArtifactNotFoundError("No artifact with that path in this project")
    step = steps[0]
    outputs, copies = step.get("outputs") or {}, step.get("artifacts") or {}
    key = next((k for k, v in {**outputs, **copies}.items() if v == uri), "output_path")
    rows = [r for r in await run_store.artifacts(None, ENTRY_SCAN_LIMIT, project_id) if r["uri"] == uri]
    category = contract_category(rows[0]["category"]) if rows else "dataset"
    tag = rows[0].get("tag") if rows else None
    kind = KIND_LABELS.get(category, category)
    if step.get("type") == "optimization":
        kind_label = f"{kind} (optimized{', ' + tag if tag else ''})"
    else:
        kind_label = f"{kind} ({tag})" if tag else kind
    up = await run_store.lineage(uri, project_id, "up")
    down = await run_store.lineage(uri, project_id, "down", depth=1)
    used_by = []
    for edge in down["edges"]:
        if edge["src"] == uri:
            run = f" · run #{edge['run_number']}" if edge.get("run_number") else ""
            label = f"{edge['step_name']}{run}"
            if label not in used_by:
                used_by.append(label)
    local = "://" not in uri
    return {
        "uri": uri,
        "name": short_name(uri),
        "category": category,
        "kind_label": kind_label,
        "step_label": step.get("name") or step["node_id"],
        "run_number": step.get("run_number"),
        "execution_id": step["execution_id"],
        "location": "s3" if uri.startswith(("s3://", "gs://", "az://")) else "url" if not local else "local",
        "object_store_copy": local and key in copies and outputs.get(key) == uri,
        "used_by": used_by,
        "made_from": [short_name(u) for u in _nearest_inputs(up, uri)],
        "files": await asyncio.to_thread(_files, Path(uri)) if local else [],
    }


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in TEXT_SUFFIXES:
        return "text"
    try:
        with path.open("rb") as handle:
            head = handle.read(1024)
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "binary"
    return "text" if b"\0" not in head else "binary"


def _preview(root: str, file: str) -> dict[str, Any]:
    base = os.path.realpath(root)
    if not _inside_roots(base):
        raise ArtifactNotFoundError("No local artifact with that path in this project")
    target = (
        base
        if os.path.isfile(base) and file in ("", os.path.basename(base))
        else os.path.realpath(os.path.join(base, file))
    )
    if target != base and not target.startswith(base + os.sep):
        raise ArtifactNotFoundError(f"{file} is not a file of this artifact")
    path = Path(target)
    if not path.is_file():
        raise ArtifactNotFoundError(f"{file} is not a file of this artifact")
    size = path.stat().st_size
    fmt = _format(path)
    content, truncated = None, False
    if fmt in ("json", "text"):
        with path.open(encoding="utf-8", errors="replace") as handle:
            content = handle.read(PREVIEW_CHARS + 1)
        truncated = len(content) > PREVIEW_CHARS
        content = content[:PREVIEW_CHARS]
        if fmt == "json" and not truncated:
            try:
                content = json.dumps(json.loads(content), indent=2, ensure_ascii=False)[:PREVIEW_CHARS]
            except ValueError:
                fmt = "text"
    return {"name": file or path.name, "size_bytes": size, "format": fmt, "content": content, "truncated": truncated}


async def preview(run_store: RunStore, project_id: str, uri: str, file: str) -> dict[str, Any]:
    stored = await run_store.artifact_uri(uri, project_id)
    if stored is None or "://" in stored:
        raise ArtifactNotFoundError("No local artifact with that path in this project")
    return await asyncio.to_thread(_preview, stored, file)
