"""Views of stored run snapshots (the dicts ``list_executions_with_history`` returns) for the workspace screens.

The run store keeps the orchestrator's vocabulary (``created``, ``running``, ``paused``, ``completed``, ``failed``,
``cancelled``, ``interrupted``); the screens use a smaller one, mapped here in one place.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from backend.core.pipeline.engine.metric_series import headline_metric

# Run status -> what the run lists show (ProjectLastRun / OverviewRun status).
RUN_STATUS = {
    "created": "pending",
    "pending": "pending",
    "running": "running",
    "paused": "paused",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
    "interrupted": "interrupted",  # the server stopped while it ran; it cannot be resumed (d15)
}
# Run status -> the canvas' run state (PipelineRunState status).
CANVAS_RUN_STATUS = {
    "created": "running",
    "pending": "running",
    "running": "running",
    "paused": "paused",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "stopped",
    "interrupted": "stopped",
}
# Step status -> the canvas' node state.
CANVAS_NODE_STATUS = {
    "pending": "waiting",
    "running": "running",
    "retrying": "running",
    "completed": "completed",
    "failed": "failed",
    "skipped": "skipped",
    "cancelled": "stopped",
}
PERCENT = 100.0  # job progress is reported in percent


def parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def run_status(run: dict[str, Any]) -> str:
    return RUN_STATUS.get(str(run.get("status") or ""), "pending")


def step_fraction(step: dict[str, Any]) -> float | None:
    """The step's progress as 0..1 (jobs report percent)."""
    progress = step.get("progress")
    if isinstance(progress, bool) or not isinstance(progress, (int, float)):
        return None
    return max(0.0, min(1.0, float(progress) / PERCENT))


def duration_seconds(run: dict[str, Any], now: datetime | None = None) -> float | None:
    """Wall time so far (running) or in all (finished)."""
    started = parse_time(run.get("started_at"))
    if started is None:
        return None
    ended = parse_time(run.get("ended_at")) or now or datetime.now(UTC)
    return max(0.0, (ended - started).total_seconds())


def last_run(run: dict[str, Any]) -> dict[str, Any] | None:
    """A ProjectLastRun: the run with its running or failed step. None for a run without a run number (made before
    run numbers existed)."""
    number = run.get("run_number")
    if not isinstance(number, int):
        return None
    steps = run.get("steps") or []
    current = next((s for s in steps if s.get("status") == "running"), None)
    failed = next((s for s in steps if s.get("status") == "failed"), None)
    return {
        "execution_id": str(run.get("execution_id")),
        "run_number": number,
        "status": run_status(run),
        "current_step": current.get("name") if current else None,
        "progress": step_fraction(current) if current else None,
        "failed_step": failed.get("name") if failed else None,
    }


def run_metric(run: dict[str, Any]) -> dict[str, Any] | None:
    """The run's headline metric ``{name, label, value}`` (annotated by the orchestrator, else computed)."""
    metric = run.get("headline_metric")
    if isinstance(metric, dict):
        return metric
    return headline_metric(run.get("steps") or [])


def run_label(run: dict[str, Any]) -> str:
    """'#12 retina-finetune', or the pipeline name for a run without a number."""
    name = str(run.get("pipeline_name") or "Pipeline")
    number = run.get("run_number")
    return f"#{number} {name}" if isinstance(number, int) else name
