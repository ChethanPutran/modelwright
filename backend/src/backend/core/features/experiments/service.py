"""What the experiment routes call: estimate, create, list, read, and pause, resume or stop an experiment as a whole;
and the runner tasks, one per live experiment, started on create and resumed when the server starts."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from backend.core.features.experiments.models import (
    TERMINAL,
    ExperimentError,
    ExperimentStateError,
    ExperimentStatus,
    RunStatus,
)
from backend.core.features.experiments.plan import plan, time_estimate
from backend.core.features.experiments.ports import ExperimentSource
from backend.core.features.experiments.runner import POLL_SECONDS, ExperimentRunner, stop_runs
from backend.core.features.experiments.store import ExperimentStore
from backend.core.features.experiments.views import experiment_view, runs_view, summary_view
from backend.core.features.sweeps.ports import TrialLauncher

logger = logging.getLogger(__name__)

ACTIONS = ("pause", "resume", "stop")


class ExperimentService:
    """Experiments of a project and the runner tasks of the live ones (one service per process)."""

    def __init__(
        self,
        store: ExperimentStore,
        launcher: TrialLauncher,
        source: ExperimentSource,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        self.store = store
        self.launcher = launcher
        self.source = source
        self.poll_seconds = poll_seconds
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------ runners

    def _lock(self, experiment_id: str) -> asyncio.Lock:
        return self._locks.setdefault(experiment_id, asyncio.Lock())

    def runner(self, experiment_id: str) -> ExperimentRunner:
        """The runner of one experiment (tests tick it directly)."""
        return ExperimentRunner(experiment_id, self.store, self.launcher, self._lock(experiment_id), self.poll_seconds)

    def _start_runner(self, experiment_id: str) -> None:
        task = self._tasks.get(experiment_id)
        if task is not None and not task.done():
            return
        task = asyncio.create_task(self.runner(experiment_id).run(), name=f"experiment-{experiment_id}")
        self._tasks[experiment_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(experiment_id, None))

    async def resume_unfinished(self) -> int:
        """Restart the runners of experiments left running or paused by a previous process; returns how many."""
        experiments = await self.store.unfinished()
        for experiment in experiments:
            self._start_runner(experiment["id"])
        if experiments:
            logger.info("Resumed %d experiment runner(s)", len(experiments))
        return len(experiments)

    async def shutdown(self) -> None:
        """Cancel the runner tasks (the experiments stay running in the store and resume on the next start)."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ------------------------------------------------------------ operations

    async def estimate(self, project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """How long the experiment would take; nothing is stored or started."""

        def work() -> dict[str, Any]:
            return time_estimate(*plan(body, project_id, self.source))

        return await asyncio.to_thread(work)

    async def create(self, project_id: str, body: dict[str, Any], user_id: str) -> dict[str, Any]:
        """Check the request, store the experiment with its runs queued and start its runner."""
        definition, _ = await asyncio.to_thread(plan, body, project_id, self.source)
        experiment = await self.store.create(project_id, definition, user_id)
        runs = await self.store.runs(experiment["id"])
        logger.info("Created experiment %s: %d arms, %d runs", experiment["id"], len(experiment["arms"]), len(runs))
        self._start_runner(experiment["id"])
        return {"id": experiment["id"], "status": experiment["status"], "runs": runs_view(experiment, runs)}

    async def page(self, project_id: str, limit: int, offset: int) -> tuple[list[dict[str, Any]], bool]:
        """The project's experiments, newest first, and whether more follow."""
        found = await self.store.for_project(project_id, limit + 1, offset)
        return [summary_view(e, await self.store.runs(e["id"])) for e in found[:limit]], len(found) > limit

    async def get(self, project_id: str, experiment_id: str) -> dict[str, Any]:
        experiment = await self.store.get(experiment_id, project_id)
        return experiment_view(experiment, await self.store.runs(experiment_id))

    async def control(self, project_id: str, experiment_id: str, action: str) -> dict[str, Any]:
        """Pause (no new runs, live ones paused), resume, or stop (live runs stopped, finished ones kept)."""
        if action not in ACTIONS:
            raise ExperimentError(f"Unknown action {action!r}; use pause, resume or stop")
        async with self._lock(experiment_id):
            status = ExperimentStatus((await self.store.get(experiment_id, project_id))["status"])
            runs = await self.store.runs(experiment_id)
            if action == "stop" and status not in TERMINAL:
                await stop_runs(self.store, self.launcher, runs)
                await self.store.set_status(experiment_id, ExperimentStatus.STOPPED, ended=True)
            elif (action, status) in (("pause", ExperimentStatus.RUNNING), ("resume", ExperimentStatus.PAUSED)):
                paused = action == "pause"
                await self.store.set_status(
                    experiment_id, ExperimentStatus.PAUSED if paused else ExperimentStatus.RUNNING
                )
                for run in runs:
                    if run["status"] == RunStatus.RUNNING:
                        await self.launcher.control(str(run["execution_id"]), action)
            else:
                raise ExperimentStateError(f"The experiment is {status}; it cannot {action}")
        if action == "resume":
            self._start_runner(experiment_id)
        logger.info("Experiment %s: %s", experiment_id, action)
        return await self.get(project_id, experiment_id)
