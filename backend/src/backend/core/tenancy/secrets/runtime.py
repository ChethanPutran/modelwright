"""Secrets for a running step (d17 §8): resolve the ``secret://NAME`` references in its settings when it starts.

``with_secrets`` wraps a stage handler wherever it runs (the API process or a shared-memory worker), like
``with_artifacts``. Before the handler starts it finds ``secret://NAME`` strings in the step's settings, asks the
secret store for each (which checks the stage and run and records the read or the denial), and keeps the values in a
context variable for the step: stage code reads one with ``step_secret(name)``. The settings themselves keep the
reference, so values never reach run snapshots, job records or logs. A denied reference fails the step.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from typing import Any

from backend.common.enums import NodeType
from backend.core.tenancy.secrets.store import NAME_PATTERN, SecretAccessError, resolve_once

logger = logging.getLogger(__name__)

REFERENCE_PREFIX = "secret://"
# Node type -> stage id of GET /pipelines/stages. Spelled out rather than read from the handler registry, whose
# import takes seconds and would block a worker's event loop.
STAGE_OF_NODE_TYPE: dict[str, str] = {
    NodeType.DATA_INGESTION.value: "data_collection",
    NodeType.DATA_PROCESSING.value: "preprocessing",
    NodeType.TOKENIZATION.value: "tokenization",
    NodeType.FEATURIZE.value: "featurize",
    NodeType.MODEL_TRAINING.value: "training",
    NodeType.MODEL_FINETUNING.value: "finetuning",
    NodeType.MODEL_EVALUATION.value: "evaluation",
    NodeType.OPTIMIZATION.value: "optimization",
    NodeType.MODEL_DEPLOYMENT.value: "deployment",
    NodeType.BATCH_INFERENCE.value: "batch_inference",
    NodeType.MODEL_GRAPH.value: "model_graph",
}

_step_secrets: ContextVar[dict[str, str] | None] = ContextVar("step_secrets", default=None)


def references(value: Any) -> Iterator[str]:
    """Secret names referenced as ``secret://NAME`` anywhere in a settings value (nested dicts and lists)."""
    if isinstance(value, str):
        if value.startswith(REFERENCE_PREFIX):
            yield value[len(REFERENCE_PREFIX) :]
    elif isinstance(value, dict):
        for item in value.values():
            yield from references(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from references(item)


def _settings_of(job: Any) -> list[Any]:
    meta = getattr(job, "metadata", None) or {}
    config = getattr(job, "config", None)
    found: list[Any] = [meta.get("node_config")]
    if config is not None and hasattr(config, "model_dump"):
        found.append(config.model_dump(mode="json"))
    elif isinstance(config, dict):
        found.append(config)
    return found


def step_secret(name: str) -> str:
    """The value of a secret this step referenced; KeyError if it did not reference it."""
    values = _step_secrets.get() or {}
    if name not in values:
        raise KeyError(f"This step did not reference secret://{name} in its settings")
    return values[name]


async def resolve_step_secrets(job: Any) -> dict[str, str]:
    """Values of the secrets a step references; raises SecretAccessError when one may not be read."""
    names = sorted({name for value in _settings_of(job) for name in references(value)})
    if not names:
        return {}
    meta = getattr(job, "metadata", None) or {}
    project_id = meta.get("project_id")
    if not project_id:  # a step outside a project-scoped run cannot be checked against a project's secrets
        raise SecretAccessError(f"This step has no project, so it cannot read secrets ({', '.join(names)})")
    node_type = str(meta.get("node_type") or "")
    stage = STAGE_OF_NODE_TYPE.get(node_type, node_type)
    execution_id = str(meta.get("execution_id") or getattr(job, "execution_id", "") or "") or None
    run_number = meta.get("run_number")
    run = f"run #{run_number}" if run_number else f"run {execution_id[:8]}" if execution_id else "a job"
    reader = f"{run} · {stage}"
    values: dict[str, str] = {}
    for name in names:
        if not NAME_PATTERN.match(name):
            continue  # not a secret name, so not a reference (a value that happens to start with the prefix)
        values[name] = await resolve_once(str(project_id), name, stage, execution_id, reader)
    logger.info("Step %s resolved %d secret(s): %s", meta.get("node_id") or "?", len(values), ", ".join(values))
    return values


def with_secrets(execute: Callable[[Any], Awaitable[Any]]) -> Callable[[Any], Awaitable[Any]]:
    async def run(job: Any) -> Any:
        values = await resolve_step_secrets(job)
        if not values:
            return await execute(job)
        token = _step_secrets.set(values)
        try:
            return await execute(job)
        finally:
            _step_secrets.reset(token)

    run.__name__ = getattr(execute, "__name__", "execute")
    return run
