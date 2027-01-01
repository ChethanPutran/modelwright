"""Move step inputs and outputs through the artifact store around each handler (d16 §8 step 3).

``with_artifacts`` wraps a stage handler's ``execute`` wherever it runs (the API process or a shared-memory worker):

* before: an input the artifact resolver wired from an upstream step (``job.metadata["input_artifacts"]``,
  field path to URI) whose local path does not exist here is downloaded and the field points at the copy;
* after: each output path the step produced is uploaded under ``runs/<execution>/<node>/<output>`` and the result
  gets ``artifacts`` (output key to URI), which later steps and the run history use. A shared-memory worker puts its
  attempt in the key (``runs/<execution>/<node>/attempt-<id>/<output>``), so a worker that lost the step cannot
  replace what the attempt that took it over uploaded (ISS-0709).

With the local store the transfers are a no-op. With either store, the inputs the artifact resolver listed
(``job.metadata["hash_inputs"]``, field path to artifact kind) are hashed once they are local, before the handler runs
(ISS-0093): ``job.metadata["input_hashes"]`` and the result's ``input_hashes`` hold ``InputHash`` dicts by field.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.core.platform.storage.artifact_store import ArtifactStore, LocalArtifactStore, get_artifact_store
from backend.core.platform.storage.content_hash import content_sha256
from backend.core.platform.storage.contracts import contract_of

logger = logging.getLogger(__name__)

# Result keys that name files a step wrote (endpoint and routes are not files).
FILE_OUTPUTS = (
    "output_path", "model_path", "report_path", "checkpoint", "tokenizer_path", "normalization_path", "reward_model_path",
)
# Job metadata naming this attempt at the step (set by a shared-memory worker from its lease token).
ATTEMPT_KEY = "attempt_id"
# A result key listing more output keys to upload: a plugin's stage (D27 §5) names its outputs by artifact kind.
PRODUCED_KEY = "produced"


def _get(job: Any, path: str) -> Any:
    obj = job
    for part in path.split("."):
        obj = obj.get(part) if isinstance(obj, dict) else getattr(obj, part, None)
    return obj


def _set(job: Any, path: str, value: str) -> None:
    *parents, last = path.split(".")
    obj = job
    for part in parents:
        obj = obj.get(part) if isinstance(obj, dict) else getattr(obj, part)
    if isinstance(obj, dict):
        obj[last] = value
    else:
        setattr(obj, last, value)


def materialize_inputs(job: Any, store: ArtifactStore) -> dict[str, str]:
    """Download inputs that are not on this machine; returns {field: local path} for the ones replaced."""
    replaced: dict[str, str] = {}
    for path, uri in (getattr(job, "metadata", None) or {}).get("input_artifacts", {}).items():
        current = _get(job, path)
        if current and Path(str(current)).exists():
            continue
        local = str(store.open_local(uri))
        _set(job, path, local)
        replaced[path] = local
    if replaced:
        logger.info("Downloaded step inputs: %s", replaced)
    return replaced


def upload_outputs(job: Any, result: dict[str, Any], store: ArtifactStore) -> dict[str, str]:
    """Upload the files a step produced; returns {output key: URI}."""
    meta = getattr(job, "metadata", None) or {}
    execution = str(meta.get("execution_id") or getattr(job, "execution_id", None) or "adhoc")
    node = str(meta.get("node_id") or getattr(job, "node_id", None) or getattr(job, "job_id", "step"))
    folder = f"runs/{execution}/{node}"
    if meta.get(ATTEMPT_KEY):
        folder += f"/attempt-{meta[ATTEMPT_KEY]}"
    uploaded: dict[str, str] = {}
    produced = result.get(PRODUCED_KEY)
    extra = [k for k in produced if isinstance(k, str) and k not in FILE_OUTPUTS] if isinstance(produced, list) else []
    for key in [*FILE_OUTPUTS, *extra]:
        value = result.get(key)
        if isinstance(value, str) and value and Path(value).exists():
            uploaded[key] = store.put(Path(value), f"{folder}/{key}")
    return uploaded


class InputHash(BaseModel):
    """The content hash of one input a step read, as the run snapshot stores it."""

    kind: str = Field(description="artifact kind of the input field, e.g. 'data', 'model', 'tokenizer'")
    path: str = Field(description="the input's path as the step was given it (before a download from the store)")
    sha256: str = Field(description="hex sha256 of the file, or of the folder's sorted relative paths and file hashes")
    contract: dict[str, Any] | None = Field(
        default=None, description="what a consumer depends on (D22 §6.2): columns, classes or vocabulary; None if unread"
    )
    commit: str | None = Field(
        default=None, description="for a model read from the Hugging Face Hub: the commit it was downloaded at"
    )


def _listed_inputs(job: Any) -> dict[str, str]:
    """The kinds of the inputs the artifact resolver asked to hash, by field path ({} when none)."""
    meta = getattr(job, "metadata", None)
    fields = meta.get("hash_inputs") if isinstance(meta, dict) else None
    return {str(f): str(k) for f, k in fields.items()} if isinstance(fields, dict) else {}


def hash_inputs(job: Any, given_paths: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Hash the job's listed inputs that exist on this machine; {field path: InputHash dict}. ``given_paths`` are the
    field values before ``materialize_inputs`` replaced them, recorded instead of the download location. A hub model
    name or a path that cannot be read is left out (logged), so hashing never fails a step."""
    meta = getattr(job, "metadata", None)
    fields = _listed_inputs(job)
    if not isinstance(meta, dict) or not fields:
        return {}
    hashes: dict[str, dict[str, Any]] = {}
    for field, kind in fields.items():
        value = _get(job, field)
        if not isinstance(value, str) or not value:
            continue
        given = (given_paths or {}).get(field)
        try:
            digest = content_sha256(Path(value).expanduser())
        except OSError as exc:
            logger.warning("Could not hash input %s (%s): %s", field, value, exc)
            continue
        if digest is not None:
            path = given if isinstance(given, str) and given else value
            contract = contract_of(Path(value).expanduser(), kind)
            hashes[field] = InputHash(kind=kind, path=path, sha256=digest, contract=contract).model_dump(exclude_none=True)
    if hashes:
        meta["input_hashes"] = hashes
        logger.info("Hashed step inputs: %s", {f: h["sha256"][:12] for f, h in hashes.items()})
    return hashes


def with_artifacts(execute: Callable[[Any], Awaitable[Any]]) -> Callable[[Any], Awaitable[Any]]:
    async def run(job: Any) -> Any:
        store = get_artifact_store()
        is_local = isinstance(store, LocalArtifactStore)
        given_paths = {field: _get(job, field) for field in _listed_inputs(job)}
        if not is_local:
            await asyncio.to_thread(materialize_inputs, job, store)
        hashes = await asyncio.to_thread(hash_inputs, job, given_paths)
        result = await execute(job)
        if hashes and isinstance(result, dict):
            result["input_hashes"] = hashes
        if not is_local and isinstance(result, dict):
            artifacts = await asyncio.to_thread(upload_outputs, job, result, store)
            if artifacts:
                result["artifacts"] = artifacts
        return result

    run.__name__ = getattr(execute, "__name__", "execute")
    return run
