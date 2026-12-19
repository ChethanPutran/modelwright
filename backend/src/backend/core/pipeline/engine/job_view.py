"""The compact, JSON-safe view of a job used by the Jobs list and stored in the run store's ``jobs`` table."""

from __future__ import annotations

import logging
from typing import Any

from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

SECRET_KEYS = ("api_key", "api_keys", "token", "password", "secret")
SUMMARY_KEYS = ("count", "output_path", "total_characters", "elapsed_seconds")


def _masked(config: Any) -> Any:
    """``config`` with credential-like values replaced, so a job listing never shows them."""
    if not isinstance(config, dict):
        return config
    return {
        key: ("***" if value and any(s in key.lower() for s in SECRET_KEYS) else value) for key, value in config.items()
    }


def job_summary(job: Any) -> dict[str, Any]:
    """Compact view of a job for the Active Jobs and History tabs (result and metadata left out)."""
    from backend.core.pipeline.engine.control import controls, step_scope

    data: dict[str, Any] = job.model_dump(mode="json", exclude={"result", "metadata"})
    if "config" in data:
        data["config"] = _masked(data["config"])
    config = getattr(job, "config", None)
    topic = getattr(config, "topic", None) if config is not None else None
    job_type = data.get("job_type") or "job"
    # A data job (ISS-0200) carries the name its screen gave it ("Import owner/name").
    name = str((job.metadata or {}).get("display_name") or "") or (
        job_type.replace("_", " ").capitalize() + (f": {topic}" if topic else "")
    )
    result = job.result or {}
    try:
        control = controls.node_state(*step_scope(job.execution_id, job.node_id, job.job_id))
    except (KeyError, TypeError, ValueError) as exc:
        logger.debug("No control state for job %s: %s", job.job_id, exc)
        control = None
    data.update(
        {
            "control": control,
            "id": data["job_id"],
            "name": name,
            "type": job_type,
            "project_id": str((job.metadata or {}).get("project_id") or DEFAULT_PROJECT),
            "summary": {k: result[k] for k in SUMMARY_KEYS if k in result},
        }
    )
    return data
