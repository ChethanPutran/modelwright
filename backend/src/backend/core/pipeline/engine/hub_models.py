"""Models named ``hf://owner/name`` become local folders before a step runs (D24 §6.1).

``with_hub_models`` wraps a stage handler inside ``with_secrets``, so the step's ``hub_token`` (a ``secret://NAME``
reference) is readable. Every model input of the step that starts with ``hf://`` is downloaded to
``<runtime>/models/hub/...`` off the event loop and replaced by that folder, so evaluation, batch inference,
optimization and deployment read a Hub model like any other model folder.

The run records which commit it used (ISS-0541): the revision is resolved to a commit first and that commit is
downloaded. The step's result carries ``hub_models`` ({field: repo, requested revision, commit}) and an entry in
``input_hashes`` for the field, hashed like any local model with the commit beside it, so the step fingerprint, the
run comparison and the registry lineage see a Hub model like a local one."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.hub import HubError, Pulled, parse_ref, pull_model
from backend.core.pipeline.engine.artifact_resolver import INPUT_FIELDS, _get, _set
from backend.core.platform.config import settings
from backend.core.platform.storage.content_hash import content_sha256
from backend.core.platform.storage.contracts import contract_of
from backend.core.platform.storage.step_artifacts import InputHash
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX, step_secret

logger = logging.getLogger(__name__)


def hub_fields(job: Any) -> list[str]:
    job_type = getattr(getattr(job, "job_type", None), "value", getattr(job, "job_type", None))
    return [path for path, kind, _ in INPUT_FIELDS.get(job_type or "", []) if kind == "model"]


def _input_hash(given: str, pulled: Pulled) -> dict[str, Any] | None:
    """The input hash entry of a downloaded model; None when its content cannot be hashed (hashing never fails a step)."""
    try:
        digest = content_sha256(pulled.folder)
    except OSError as exc:
        logger.warning("Could not hash the Hub model %s: %s", given, exc)
        return None
    if digest is None:
        return None
    entry = InputHash(
        kind="model",
        path=given,
        sha256=digest,
        contract=contract_of(Path(pulled.folder), "model"),
        commit=pulled.commit,
    )
    return entry.model_dump(exclude_none=True)


async def localize_hub_models(job: Any) -> dict[str, dict[str, Any]]:
    """Replace every ``hf://`` model input of the job by its downloaded folder and record the commit in the job's
    metadata; returns {field: {repo, requested, commit, folder}}."""
    found: dict[str, dict[str, Any]] = {}
    for path in hub_fields(job):
        given = _get(job, path)
        try:
            ref = parse_ref(given)
        except ValueError as exc:
            raise HubError(str(exc)) from exc
        if ref is None:
            continue
        reference = getattr(getattr(job, "config", None), "hub_token", "") or ""
        token = step_secret(reference.removeprefix(REFERENCE_PREFIX)) if reference else None
        pulled = await asyncio.to_thread(pull_model, ref, settings.RUNTIME_PATH, token)
        _set(job, path, str(pulled.folder))
        found[path] = {
            "repo": ref.repo_id,
            "requested": ref.revision,
            "commit": pulled.commit,
            "folder": str(pulled.folder),
        }
        meta = getattr(job, "metadata", None)
        if isinstance(meta, dict):
            entry = await asyncio.to_thread(_input_hash, f"hf://{ref.repo_id}@{pulled.commit}", pulled)
            meta.setdefault("hub_models", {})[path] = found[path]
            if entry is not None:
                meta.setdefault("input_hashes", {})[path] = entry
    return found


def with_hub_models(execute: Callable[[Any], Awaitable[Any]]) -> Callable[[Any], Awaitable[Any]]:
    async def run(job: Any) -> Any:
        found = await localize_hub_models(job)
        result = await execute(job)
        if found and isinstance(result, dict):
            result["hub_models"] = found
            hashes = (getattr(job, "metadata", None) or {}).get("input_hashes")
            if hashes:  # the same dict the artifact hook writes into the result
                result["input_hashes"] = hashes
        return result

    run.__name__ = getattr(execute, "__name__", "execute")
    return run
