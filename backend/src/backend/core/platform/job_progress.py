"""Progress, pause and stop for the work of a data job (a Hub import, labeling suggestions, saving labels).

The data jobs run as one-step orchestrator runs (ISS-0200). Their work gets a ``JobProgress``: ``update`` reports
progress through the step's reporter and, at that point, honours the step's run controls (``RunControls`` state read
through ``control``): a stopped job raises ``JobStopped``; a paused job waits there when ``update`` is called from a
worker thread (work on an event loop never blocks it, so it does not hold). ``JobStarter`` is how the data services
start such a job without importing the orchestrator.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel

logger = logging.getLogger(__name__)

PAUSED, STOPPED = "paused", "stopped"
PAUSE_POLL_SECONDS = 0.2


class JobStopped(RuntimeError):
    """The job was stopped before it finished."""


class JobStarter(Protocol):
    """Starts a data job from its config (``core/engines/datasets/data_job_configs.py``) as an orchestrator run in
    ``project_id``, with ``job_id`` (a UUID string) when given; returns ``{"job_id", "execution_id"}``."""

    async def start_data_job(
        self, config: BaseModel, name: str, project_id: str, user_id: str | None, job_id: str | None = None
    ) -> dict[str, Any]: ...

    async def stop_data_job(self, job_id: str) -> bool:
        """Stop the job when it is still running; False when it is not."""
        ...


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class JobProgress:
    """Handed to a data job's work: ``update`` may be called from the event loop or from a worker thread."""

    def __init__(
        self,
        job_id: str,
        report: Callable[[float, str], None],
        control: Callable[[], str | None] = lambda: None,
        hold_on_pause: bool = True,
    ) -> None:
        self.job_id = job_id
        self._report = report
        self._control = control
        self._hold = hold_on_pause
        self._stop = threading.Event()

    def stop(self) -> None:
        """Stop the work at its next ``update`` (its step was cancelled)."""
        self._stop.set()

    def stopped(self) -> bool:
        return self._stop.is_set() or self._control() == STOPPED

    def _check(self) -> None:
        state = self._control()
        while state == PAUSED and self._hold and not self._stop.is_set() and not _on_event_loop():
            time.sleep(PAUSE_POLL_SECONDS)
            state = self._control()
        if self._stop.is_set() or state == STOPPED:
            raise JobStopped(f"Job {self.job_id} was stopped")

    def check(self) -> None:
        """Raise JobStopped once the job is stopped, and wait here while it is paused (worker threads only); for
        loops that run too often to report progress every time."""
        self._check()

    def update(self, progress: float, message: str) -> None:
        """Record progress (0-100) and a status line; raises JobStopped once the job is stopped, and waits here while
        it is paused (worker threads only)."""
        self._check()
        self._report(round(max(0.0, min(100.0, progress)), 1), message)
