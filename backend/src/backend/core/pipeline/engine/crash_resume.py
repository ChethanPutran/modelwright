"""Automatic resume of a step whose worker died (d21 "Compute"), bounded by ``COMPUTE_CRASH_RESUME_MAX_ATTEMPTS``.

When a worker stops renewing its lease, another worker reclaims the task (``SharedMemoryStore.claim_stale_tasks``).
Before it runs again, ``plan_crash_resume`` decides:

- ``resume``: a training step (its config has ``resume_from``) whose output folder holds a checkpoint continues from
  the latest one (``resume_from`` is set to the output folder, as the Re-run dialog does);
- ``restart``: any other step starts over, as it always did, but the attempt is counted and recorded;
- ``give_up``: the step already lost ``max_attempts`` workers, so it fails with a message instead of looping.

A step whose whole unit stopped reporting is placed again as a new task, which the dispatcher builds from the lost
one (``next_attempt``), so the count, the history and an earlier ``resume_from`` carry over. The plan is then made
where the checkpoint would be read: by the worker that takes the task (``LOST_WORKER_KEY``), or, for a multi-node
step, by the dispatcher, so that every rank resumes from the same place or none does (ISS-0717).

Each attempt is appended to the job's ``metadata["crash_resumes"]``, which travels back to the API and into the run
history of the step. The same helpers continue a preempted step (``checkpoint_resume_dir``).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from backend.core.pipeline.engine.run_insights import HF_CHECKPOINT_RE
from backend.core.platform.config import settings
from backend.core.tenancy.projects import project_of, project_output_path

logger = logging.getLogger(__name__)

CRASH_RESUMES_KEY = "crash_resumes"
ATTEMPTS_KEY = "crash_attempts"
LOST_WORKER_KEY = "lost_worker"  # the task replaces one whose worker was lost: plan its resume before running it
RESUME_FIELD = "resume_from"
CHECKPOINT_FOLDER = "checkpoints"
GRAPH_CHECKPOINT = "checkpoint.pt"

Action = Literal["resume", "restart", "give_up"]


@dataclass(frozen=True)
class CrashResumePlan:
    action: Action
    attempt: int
    reason: str
    resume_from: str | None = None


def checkpoint_resume_dir(config: Any, default_output_dir: Path | None = None) -> str | None:
    """The output folder to pass as ``resume_from`` when it holds a checkpoint, else None.

    ``config`` is a job's config (a model or a dict); the folder is its ``output_model_path`` or ``default_output_dir``.
    """
    configured = (
        config.get("output_model_path") if isinstance(config, dict) else getattr(config, "output_model_path", "")
    )
    folder = Path(configured) if configured else default_output_dir
    if folder is None:
        return None
    checkpoints = folder / CHECKPOINT_FOLDER
    has_hf = checkpoints.is_dir() and any(HF_CHECKPOINT_RE.match(p.name) for p in checkpoints.iterdir())
    if has_hf or (folder / GRAPH_CHECKPOINT).is_file():
        return str(folder)
    return None


def _supports_resume(config: Any) -> bool:
    return RESUME_FIELD in config if isinstance(config, dict) else hasattr(config, RESUME_FIELD)


def _default_output_dir(job_data: dict[str, Any]) -> Path | None:
    job_id = job_data.get("job_id")
    if not job_id:
        return None
    folder = project_output_path(settings.MODEL_STORAGE_PATH, "training", project_of(job_data.get("metadata") or {}), str(job_id))
    legacy = Path(settings.MODEL_STORAGE_PATH) / "training" / str(job_id)  # written before project folders (ISS-0416)
    return legacy if not folder.exists() and legacy.exists() else folder


def next_attempt(lost: dict[str, Any]) -> dict[str, Any]:
    """The part of a lost task's payload its replacement starts from: the job as it was sent and how often it has
    lost a worker."""
    carried = {"job": copy.deepcopy(lost["job"])}
    if ATTEMPTS_KEY in lost:
        carried[ATTEMPTS_KEY] = lost[ATTEMPTS_KEY]
    return carried


def plan_crash_resume(payload: dict[str, Any], max_attempts: int | None = None) -> CrashResumePlan | None:
    """What to do with a reclaimed node task whose worker died; None when automatic resume is off (0 attempts).

    ``payload`` is the task payload (``{"job": {"kind", "data"}}``); it is changed in place for ``resume`` and
    ``restart``: the attempt is counted and recorded, and ``resume_from`` is set for ``resume``."""
    limit = settings.COMPUTE_CRASH_RESUME_MAX_ATTEMPTS if max_attempts is None else max_attempts
    if limit <= 0:
        return None
    job = payload.get("job") or {}
    data = job.get("data")
    if not isinstance(data, dict):
        return None
    attempt = int(payload.get(ATTEMPTS_KEY, 0)) + 1
    if attempt > limit:
        return CrashResumePlan(
            "give_up",
            attempt,
            f"The step lost its worker {limit} times (COMPUTE_CRASH_RESUME_MAX_ATTEMPTS); "
            "check the worker machine, then re-run the step.",
        )
    payload[ATTEMPTS_KEY] = attempt
    config = data.get("config")
    folder = checkpoint_resume_dir(config, _default_output_dir(data)) if _supports_resume(config) else None
    if folder is not None and isinstance(config, dict):
        config[RESUME_FIELD] = folder
        plan = CrashResumePlan("resume", attempt, f"Resuming from the latest checkpoint in {folder}", folder)
    else:
        plan = CrashResumePlan("restart", attempt, "No checkpoint to resume from; the step starts over")
    metadata = data.setdefault("metadata", {})
    if isinstance(metadata, dict):
        metadata.setdefault(CRASH_RESUMES_KEY, []).append(
            {
                "attempt": attempt,
                "action": plan.action,
                "resume_from": plan.resume_from,
                "at": datetime.now(UTC).isoformat(),
                "reason": "the worker running the step stopped renewing its lease",
            }
        )
    logger.warning("Worker of a step died (attempt %s of %s): %s", attempt, limit, plan.reason)
    return plan
