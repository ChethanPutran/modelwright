"""Checkpoint retention across a project's existing runs: apply a policy to steps that finished before it was saved,
and add up the checkpoints on disk (the project's usage, ISS-0136).

A step that is still running is never touched. A step that did not complete (stopped, failed, cancelled) keeps its
newest checkpoint, which is what it resumes from. ``enforce_quota`` deletes the oldest checkpoints of finished steps
until the project fits its quota. Plain functions over run snapshots; the callers run them off the
event loop.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.core.engines.ml.training.retention import RetentionPolicy, delete_checkpoints
from backend.core.features.checkpoints.apply import apply_retention
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.run_insights import (
    GRAPH_CHECKPOINT_FILE,
    TRAINING_STEP_TYPES,
    scan_checkpoints,
    step_status,
)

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


def _step_folder(step: dict[str, Any]) -> Path | None:
    outputs = step.get("outputs") or {}
    folder = outputs.get("model_path") or outputs.get("output_path")
    return Path(folder) if isinstance(folder, str) and folder else None


def enforce_quota(runs: list[dict[str, Any]], quota_bytes: int, policy: RetentionPolicy) -> dict[str, int]:
    """Delete the oldest checkpoints of finished steps until the project's checkpoints fit ``quota_bytes``.

    Never deletes from a running step, the resume point of a step that did not complete (its newest checkpoint), or a
    graph's rolling ``checkpoint.pt``; when only those are left the project stays over quota. Same result shape as
    ``sweep_runs``."""
    used = project_used_bytes(runs)
    result = {"steps": 0, "checkpoints": 0, "freed_bytes": 0}
    if used <= quota_bytes:
        return result
    candidates: list[tuple[str, int, Path, dict[str, Any]]] = []
    for step in _training_steps(runs):
        status = step_status(step.get("status"))
        folder = _step_folder(step)
        if status in LIVE_STEP_STATES or folder is None:
            continue
        found = [c for c in scan_checkpoints(step) if Path(str(c.get("uri") or "")) != folder / GRAPH_CHECKPOINT_FILE]
        newest = max(found, key=lambda c: c["step"], default=None)
        for c in found:
            if status != "completed" and c is newest:
                continue
            candidates.append((str(c.get("created_at") or ""), int(c["step"]), folder, c))
    doomed: dict[Path, list[dict[str, Any]]] = {}
    for _, _, folder, checkpoint in sorted(candidates, key=lambda t: (t[0], t[1])):
        if used <= quota_bytes:
            break
        doomed.setdefault(folder, []).append(checkpoint)
        used -= int(checkpoint.get("size_bytes") or 0)
    for folder, checkpoints in doomed.items():
        try:
            pruned = delete_checkpoints(folder, checkpoints, policy, f"project quota of {quota_bytes} bytes")
        except OSError:
            logger.exception("Checkpoint quota enforcement failed in %s", folder)
            continue
        if pruned:
            result["steps"] += 1
            result["checkpoints"] += len(pruned)
            result["freed_bytes"] += sum(int(p.get("size_bytes") or 0) for p in pruned)
    return result


def add_results(first: dict[str, int], second: dict[str, int]) -> dict[str, int]:
    """Two sweep results summed."""
    return {key: first[key] + second[key] for key in first}
