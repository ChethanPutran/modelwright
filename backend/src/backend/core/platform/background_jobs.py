"""Background jobs that are not pipeline steps: a Hub import, saving labels as a dataset version, scoring items.

A job runs as an asyncio task in the API process (blocking parts go to a worker thread), reports its progress, and
is recorded in the run store's ``jobs`` table through a sink, so ``GET /jobs`` and ``GET /jobs/{job_id}`` show it like
any job. Job ids are UUIDs, as the jobs routes expect.

Control (``POST /jobs/{job_id}/stop|pause|resume``, ISS-0151): stop takes effect at the job's next progress report;
pause is offered only by jobs started with ``pausable=True`` (their work reports from a worker thread, which waits in
``update`` while paused). A server shutdown stops every job; rows left unfinished by a crash are marked ``interrupted``
when the run store starts. These jobs are not orchestrator steps and do not run on shared-memory workers (ISS-0200).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

JobSink = Callable[[dict[str, Any]], Awaitable[None]]
SAVE_INTERVAL_S = 1.0


class JobStopped(RuntimeError):
    """The job was stopped (by a user or a server shutdown) before it finished."""


class JobControlError(ValueError):
    """The job cannot take this action (e.g. pausing a job that cannot pause)."""


def new_job_id() -> str:
    """A job id (a UUID, as the jobs routes expect); pass it to ``start`` to record it elsewhere first."""
    return str(uuid.uuid4())


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Progress:
    """Handed to a job's work: ``update`` may be called from the event loop or from a worker thread."""

    def __init__(self, jobs: BackgroundJobs, record: dict[str, Any], loop: asyncio.AbstractEventLoop) -> None:
        self._jobs = jobs
        self._record = record
        self._loop = loop
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self._last_save = 0.0

    @property
    def job_id(self) -> str:
        return str(self._record["job_id"])

    def stopped(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()
        self._running.set()  # a paused job wakes up to stop

    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise JobStopped(f"Job {self.job_id} was stopped")

    def update(self, progress: float, message: str) -> None:
        """Record progress (0–100) and a status line; raises JobStopped once the job is stopped. Called from a worker
        thread, it waits here while the job is paused."""
        self._check_stop()
        if not self._on_loop() and not self._running.is_set():
            self._running.wait()  # stop() sets it too
            self._check_stop()
        self._record.update(progress=round(max(0.0, min(100.0, progress)), 1), summary=message, updated_at=_now())
        if time.monotonic() - self._last_save >= SAVE_INTERVAL_S:
            self._last_save = time.monotonic()
            snapshot = dict(self._record)
            if self._on_loop():
                self._jobs.save_soon(snapshot)
            else:
                self._loop.call_soon_threadsafe(self._jobs.save_soon, snapshot)

    def _on_loop(self) -> bool:
        try:
            return asyncio.get_running_loop() is self._loop
        except RuntimeError:
            return False


class BackgroundJobs:
    """Starts jobs and keeps their records; one instance per process (``dependencies.data``)."""

    def __init__(self, sink: JobSink | None = None) -> None:
        self._sink = sink
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._progress: dict[str, Progress] = {}
        self._records: dict[str, dict[str, Any]] = {}
        self._pausable: set[str] = set()
        self._pending_saves: set[asyncio.Task[None]] = set()

    def save_soon(self, record: dict[str, Any]) -> None:
        if self._sink is None:
            return
        task = asyncio.get_running_loop().create_task(self._save(record))
        self._pending_saves.add(task)
        task.add_done_callback(self._pending_saves.discard)

    async def _save(self, record: dict[str, Any]) -> None:
        if self._sink is not None:
            try:
                await self._sink(record)
            except Exception:
                logger.exception("Could not record job %s", record.get("job_id"))

    async def start(
        self,
        job_type: str,
        name: str,
        project_id: str,
        user_id: str | None,
        work: Callable[[Progress], Awaitable[dict[str, Any]]],
        on_end: Callable[[str, dict[str, Any] | None, str | None], Awaitable[None]] | None = None,
        job_id: str | None = None,
        pausable: bool = False,
    ) -> str:
        """Start ``work`` and return the job id. ``on_end(status, result, error)`` runs when it ends. ``pausable``:
        the work reports progress from a worker thread, so pause can hold it in ``Progress.update``."""
        job_id = job_id or new_job_id()
        now = _now()
        record: dict[str, Any] = {
            "job_id": job_id,
            "job_type": job_type,
            "type": job_type,
            "name": name,
            "status": "running",
            "progress": 0.0,
            "created_at": now,
            "started_at": now,
            "updated_at": now,
            "user_id": user_id,
            "project_id": project_id,
            "summary": "Starting",
        }
        progress = Progress(self, record, asyncio.get_running_loop())
        await self._save(dict(record))
        task = asyncio.create_task(self._run(record, progress, work, on_end), name=f"job-{job_type}-{job_id}")
        self._tasks[job_id] = task
        self._progress[job_id] = progress
        self._records[job_id] = record
        if pausable:
            self._pausable.add(job_id)
        task.add_done_callback(lambda _: self._forget(job_id))
        return job_id

    def _forget(self, job_id: str) -> None:
        self._tasks.pop(job_id, None)
        self._progress.pop(job_id, None)
        self._records.pop(job_id, None)
        self._pausable.discard(job_id)

    async def control(self, job_id: str, action: str, project_id: str) -> dict[str, Any]:
        """Stop, pause or resume a running job of ``project_id``: KeyError when there is none, JobControlError when
        the job cannot take the action."""
        progress, record = self._progress.get(job_id), self._records.get(job_id)
        if progress is None or record is None or record.get("project_id") != project_id:
            raise KeyError(f"Job {job_id} not found")
        if action == "stop":
            progress.stop()
            state = "stopping"
        elif action in ("pause", "resume"):
            if job_id not in self._pausable:
                raise JobControlError(f"A {record['job_type']} job cannot be paused; stop it and start it again")
            if action == "pause":
                progress.pause()
                record.update(status="paused", updated_at=_now())
            else:
                progress.resume()
                record.update(status="running", updated_at=_now())
            await self._save(dict(record))
            state = str(record["status"])
        else:
            raise JobControlError(f"Unknown action {action!r}; use stop, pause or resume")
        logger.info("Background job %s: %s requested", job_id, action)
        return {"job_id": job_id, "action": action, "state": state}

    async def _run(
        self,
        record: dict[str, Any],
        progress: Progress,
        work: Callable[[Progress], Awaitable[dict[str, Any]]],
        on_end: Callable[[str, dict[str, Any] | None, str | None], Awaitable[None]] | None,
    ) -> None:
        result: dict[str, Any] | None = None
        error: str | None = None
        try:
            result = await work(progress)
            record.update(status="completed", progress=100.0, summary=str(result.get("summary") or "Done"))
            record["metrics"] = {k: v for k, v in result.items() if isinstance(v, int | float | str) and k != "summary"}
        except JobStopped as exc:
            error = str(exc)
            record.update(status="cancelled", error=error)
            logger.info("Job %s (%s) was stopped", record["job_id"], record["job_type"])
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            logger.exception("Job %s (%s) failed", record["job_id"], record["job_type"])
            record.update(status="failed", error=error)
        record.update(completed_at=_now(), updated_at=_now())
        await self._save(dict(record))
        if on_end is not None:
            try:
                await on_end(str(record["status"]), result, error)
            except Exception:
                logger.exception("The end handler of job %s failed", record["job_id"])

    def running(self) -> set[str]:
        return set(self._tasks)

    async def wait(self, job_id: str) -> None:
        """Wait for a job of this process to end (tests)."""
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait({task})
        if self._pending_saves:
            await asyncio.wait(set(self._pending_saves))

    async def shutdown(self) -> None:
        """Stop every job at its next progress report and wait for them."""
        for progress in self._progress.values():
            progress.stop()
        tasks = list(self._tasks.values())
        if tasks:
            await asyncio.wait(tasks, timeout=10)
