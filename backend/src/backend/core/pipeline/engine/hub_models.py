"""Models named ``hf://owner/name`` become local folders before a step runs (D24 §8).

``with_hub_models`` wraps a stage handler inside ``with_secrets``, so the step's ``hub_token`` (a ``secret://NAME``
reference) is readable. Every model input of the step that starts with ``hf://`` is downloaded to
``<runtime>/models/hub/...`` off the event loop and replaced by that folder, so evaluation, batch inference,
optimization and deployment read a Hub model like any other model folder."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from backend.core.engines.ml.hub import HubError, parse_ref, pull_model
from backend.core.pipeline.engine.artifact_resolver import INPUT_FIELDS, _get, _set
from backend.core.platform.config import settings
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX, step_secret

logger = logging.getLogger(__name__)


def hub_fields(job: Any) -> list[str]:
    job_type = getattr(getattr(job, "job_type", None), "value", getattr(job, "job_type", None))
    return [path for path, kind, _ in INPUT_FIELDS.get(job_type or "", []) if kind == "model"]


async def localize_hub_models(job: Any) -> dict[str, str]:
    """Replace every ``hf://`` model input of the job by its downloaded folder; returns {field: folder}."""
    found: dict[str, str] = {}
    for path in hub_fields(job):
        try:
            ref = parse_ref(_get(job, path))
        except ValueError as exc:
            raise HubError(str(exc)) from exc
        if ref is None:
            continue
        reference = getattr(getattr(job, "config", None), "hub_token", "") or ""
        token = step_secret(reference.removeprefix(REFERENCE_PREFIX)) if reference else None
        folder = await asyncio.to_thread(pull_model, ref, settings.RUNTIME_PATH, token)
        _set(job, path, str(folder))
        found[path] = str(folder)
    return found


def with_hub_models(execute: Callable[[Any], Awaitable[Any]]) -> Callable[[Any], Awaitable[Any]]:
    async def run(job: Any) -> Any:
        await localize_hub_models(job)
        return await execute(job)

    run.__name__ = getattr(execute, "__name__", "execute")
    return run
