# app/core/pipeline/engine/handlers/base_handler.py
"""Base class of the stage handlers: job status updates, live progress, and pause/stop checks."""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, Protocol

from backend.common.job_models import BaseJob
from backend.core.pipeline.engine.connections import manager as _websocket_manager
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY, append_point, metric_point

logger = logging.getLogger(__name__)

# Progress at or above this, or a jump of at least this step, is a milestone that is always reported.
_MILESTONE_PROGRESS = 90
_MILESTONE_STEP = 10

# Set by the orchestrator: async fn(execution_id, node_id, job_id, data) that
# emits an execution_update (UI + execution logs). Absent in remote workers.
stage_reporter: Callable[..., Awaitable[None]] | None = None


POLLS_CONTROL_KEY = "polls_control"  # job.metadata: the handler reads its own stop request (see _control_for)


class StepStopped(RuntimeError):
    """Raised from a progress report when the user stopped a step that does not poll for it itself."""


class ProgressSink(Protocol):
    """Where handlers send live updates: the WebSocket manager in the API, a Redis publisher in remote workers."""

    async def broadcast_to_all_clients(self, data: dict[str, Any], /) -> None: ...

    async def notify_job_update(self, job_id: str, data: dict[str, Any], /) -> None: ...


# Replaced by shared-memory workers (pipeline_bridge) so handler progress is relayed through Redis.
manager: ProgressSink = _websocket_manager


class BaseHandler[T: BaseJob](ABC):
    """Base class for all job handlers"""

    # A running step of this handler can be paused (POST .../pause answers 400 otherwise, e.g. a Hub import whose held
    # download would time out).
    can_pause: ClassVar[bool] = True
    # Stop asks the running step to end at its next control check instead of cancelling its task (so it also ends
    # on a shared-memory worker and cleans up); a step that then fails is recorded as stopped.
    cooperative_stop: ClassVar[bool] = False

    @abstractmethod
    async def execute(self, job: T) -> dict[str, Any]:
        """Execute the job"""
        pass
    
    async def _broadcast(self, message: dict[str, Any]) -> None:
        """
        Send a message to every connected WebSocket client. Looks up the
        module-level `manager` at call time, so shared-memory workers (which
        swap it for a Redis publisher) relay it through the API.
        """
        try:
            await manager.broadcast_to_all_clients(message)
        except Exception:
            logger.exception("Failed to broadcast %s", message.get("type"))

    # ------------------------------------------------------------------
    # Live progress for long-running stages
    # ------------------------------------------------------------------

    async def _report(self, job: T, progress: float | None, message: str,
                      level: str = "info", metrics: dict[str, Any] | None = None) -> None:
        """Record progress on the job and stream it to the UI and execution logs."""
        if progress is not None:
            job.progress = round(float(progress), 1)
        status = {"progress": job.progress, "message": message, "level": level,
                  "updated_at": time.time(), **({"metrics": metrics} if metrics else {})}
        job.metadata["stage_status"] = status
        data = {"node_status": "running", "progress": job.progress, "message": message, "level": level}
        if metrics:
            data["metrics"] = metrics
        execution_id = getattr(job, "execution_id", None)
        try:
            if execution_id and stage_reporter is not None:
                await stage_reporter(str(execution_id), getattr(job, "node_id", None), str(job.job_id), data)
            elif execution_id:
                await self._broadcast({"type": "execution_update", "execution_id": str(execution_id),
                                       "data": {**data, "execution_id": str(execution_id),
                                                "node_id": getattr(job, "node_id", None),
                                                "job_id": str(job.job_id)}})
            else:
                await manager.notify_job_update(str(job.job_id), {"status": "running", **data})
        except Exception:
            logger.debug("Could not publish stage progress", exc_info=True)

    def _control_for(self, job: T) -> Callable[[], str | None]:
        """User pause/stop state for this job's step ('paused' | 'stopped' | None)."""
        from backend.core.pipeline.engine.control import controls, step_scope

        scope = step_scope(getattr(job, "execution_id", None), getattr(job, "node_id", None), job.job_id)
        if isinstance(getattr(job, "metadata", None), dict):
            job.metadata[POLLS_CONTROL_KEY] = True  # this step ends itself on a stop; its progress reports need not
        return lambda: controls.node_state(*scope)

    async def _run_with_progress(self, job: T, work: Callable[..., Any], *args: Any,
                                 min_interval: float = 1.0, **kwargs: Any) -> Any:
        """
        Run blocking `work(*args, report=..., **kwargs)` in a thread. `report(progress,
        message, metrics=None)` may be called from that thread; messages are
        forwarded at most every `min_interval` seconds (milestones always).
        """
        report = self._reporter(job, min_interval)
        return await asyncio.to_thread(work, *args, report=report, **kwargs)

    def _reporter(self, job: T, min_interval: float = 1.0) -> Callable[..., None]:
        """``report(progress, message, metrics=None)`` for ``job``, callable from the event loop or a worker thread;
        messages are forwarded at most every ``min_interval`` seconds (milestones always). Make it on the loop."""
        from backend.core.pipeline.engine.control import STOPPED, controls, step_scope

        loop = asyncio.get_running_loop()
        last = {"t": 0.0, "p": -1.0}
        scope = step_scope(getattr(job, "execution_id", None), getattr(job, "node_id", None), job.job_id)

        def report(progress: float | None, message: str, metrics: dict[str, Any] | None = None) -> None:
            # A step that never looks at its stop request still ends at its next progress report (ISS-0214): a step
            # cancelled on a shared-memory worker keeps its thread, and only this makes the thread end.
            if not job.metadata.get(POLLS_CONTROL_KEY) and controls.node_state(*scope) == STOPPED:
                raise StepStopped(f"Step stopped by the user ({message})")
            point = metric_point(metrics)
            if point is not None:  # recorded even when the message below is throttled
                append_point(job.metadata.setdefault(METRIC_SERIES_KEY, []), point)
            now = time.monotonic()
            milestone = progress is None or progress >= _MILESTONE_PROGRESS or (progress - last["p"]) >= _MILESTONE_STEP
            if not milestone and now - last["t"] < min_interval:
                job.progress = round(float(progress), 1) if progress is not None else job.progress
                return
            last["t"], last["p"] = now, progress if progress is not None else last["p"]
            asyncio.run_coroutine_threadsafe(self._report(job, progress, message, metrics=metrics), loop)

        return report

    async def _update_progress(self, job: T, progress: float, message: str | None = None) -> None:
        """Update job progress"""
        if job:
            if hasattr(job, "update_progress"):
                job.update_progress(progress)
            status = getattr(getattr(job, "status", None), "value", getattr(job, "status", "running"))
            job_id = getattr(job, "job_id", job)
            await manager.notify_job_update(str(job_id), {
                "status": status,
                "progress": progress,
                "message": message
            })
    
    async def _mark_started(self, job: T) -> None:
        """Mark job as started"""
        if job:
            if hasattr(job, "mark_started"):
                job.mark_started()
            job_id = getattr(job, "job_id", job)
            await manager.notify_job_update(str(job_id), {
                "status": "running",
                "progress": 0,
                "message": "Job started"
            })
    
    async def _mark_completed(self, job: T, result: dict[str, Any]) -> None:
        """Mark job as completed"""
        if job:
            if hasattr(job, "mark_completed"):
                job.mark_completed(result)
            job_id = getattr(job, "job_id", job)
            await manager.notify_job_update(str(job_id), {
                "status": "completed",
                "progress": 100,
                "result": result
            })
    
    async def _mark_failed(self, job: T, error: str) -> None:
        """Mark job as failed"""
        if job:
            if hasattr(job, "mark_failed"):
                job.mark_failed(error)
            job_id = getattr(job, "job_id", job)
            await manager.notify_job_update(str(job_id), {
                "status": "failed",
                "error": error
            })
