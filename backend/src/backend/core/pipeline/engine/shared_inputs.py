"""Send a step's own input files to the machines that may run it (d16 §8, ISS-0737).

The artifact resolver lists the URI of every input an earlier step made. An input the step was given directly, an
uploaded dataset or a model folder, is only on the machine of the API: before the step goes to a shared worker it is put
in the artifact store too, and the worker downloads it when it has no file at that path.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from backend.core.pipeline.engine.artifact_resolver import (
    ArtifactResolutionError,
    check_input_path,
    check_input_project,
)
from backend.core.platform.storage.artifact_store import ArtifactStore, LocalArtifactStore, get_artifact_store

logger = logging.getLogger(__name__)


def _value(job: Any, path: str) -> Any:
    for part in path.split("."):
        job = job.get(part) if isinstance(job, dict) else getattr(job, part, None)
    return job


def _own_files(job: Any) -> dict[str, Path]:
    """{field: file or folder} of the inputs that are on this machine and not in the store yet."""
    meta = job.metadata
    found: dict[str, Path] = {}
    for field in meta.get("hash_inputs") or {}:
        value = _value(job, field)
        if field in (meta.get("input_artifacts") or {}) or not isinstance(value, str | Path) or not str(value):
            continue
        local = Path(value)
        if not local.is_absolute() or not local.exists():  # a model name, a URL, or not a file here
            continue
        try:  # again: what leaves the machine is only what a step may read
            check_input_path(str(value), field)
            check_input_project(str(value), field, meta.get("project_id"))
        except ArtifactResolutionError as exc:
            logger.info("Input not sent to the workers: %s", exc)
            continue
        found[field] = local
    return found


async def share_inputs(job: Any, store: ArtifactStore | None = None) -> None:
    """Upload the step's own input files and list their URIs on the job. Nothing to do with the local store."""
    if not isinstance(getattr(job, "metadata", None), dict):
        return
    store = store or get_artifact_store()
    if isinstance(store, LocalArtifactStore):
        return
    meta = job.metadata
    folder = f"runs/{meta.get('execution_id') or 'adhoc'}/{meta.get('node_id') or 'step'}/inputs"
    for field, local in _own_files(job).items():
        uri = await asyncio.to_thread(store.put, local, f"{folder}/{field}")
        meta.setdefault("input_artifacts", {})[field] = uri
