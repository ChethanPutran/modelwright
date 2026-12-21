"""Checkpoint retention across a project's existing runs: apply a policy to steps that finished before it was saved,
and add up the checkpoints on disk (the project's usage, ISS-0136).

A step that is still running is never touched. A step that did not complete (stopped, failed, cancelled) keeps its
newest checkpoint, which is what it resumes from. Plain functions over run snapshots; the callers run them off the
event loop.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.core.engines.ml.training.retention import RetentionPolicy
from backend.core.features.checkpoints.apply import apply_retention
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.run_insights import TRAINING_STEP_TYPES, scan_checkpoints, step_status

logger = logging.getLogger(__name__)

LIVE_STEP_STATES = {"pending", "running", "paused"}


def _training_steps(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        step
        for run in runs
        for step in run.get("steps") or []
        if isinstance(step, dict) and step.get("type") in TRAINING_STEP_TYPES
    ]


def project_used_bytes(runs: list[dict[str, Any]]) -> int:
    """Bytes of the checkpoints on disk across the training steps of ``runs``."""
    return sum(int(c.get("size_bytes") or 0) for step in _training_steps(runs) for c in scan_checkpoints(step))


def sweep_runs(runs: list[dict[str, Any]], policy: RetentionPolicy) -> dict[str, int]:
    """Prune the checkpoints of finished steps that ``policy`` does not keep.

    Returns ``{"steps": steps pruned, "checkpoints": checkpoints deleted, "freed_bytes": bytes freed}``."""
    steps = checkpoints = freed = 0
    for step in _training_steps(runs):
        status = step_status(step.get("status"))
        if status in LIVE_STEP_STATES:
            continue
        outputs = step.get("outputs") or {}
        folder = outputs.get("model_path") or outputs.get("output_path")
        if not isinstance(folder, str) or not folder:
            continue
        try:
            pruned = apply_retention(
                Path(folder), list(step.get(METRIC_SERIES_KEY) or []), policy, keep_newest=status != "completed"
            )
        except OSError:
            logger.exception("Retroactive checkpoint retention failed in %s", folder)
            continue
        if pruned:
            steps += 1
            checkpoints += len(pruned)
            freed += sum(int(p.get("size_bytes") or 0) for p in pruned)
    return {"steps": steps, "checkpoints": checkpoints, "freed_bytes": freed}
