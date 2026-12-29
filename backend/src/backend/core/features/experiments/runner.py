"""The loop that drives one experiment: start its runs, watch them, finish.

Every ``POLL_SECONDS`` a ``tick`` (under the experiment's lock, shared with pause, resume and stop) reads the live runs,
starts queued ones up to ``parallel_runs`` unless the experiment is paused, and ends it when no run is left: completed
when any run completed, else failed. ``FAILED_RUNS_LIMIT`` failures before any run completed end it early, since the
rest would fail the same way.
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import UTC, datetime
from typing import Any

from backend.core.features.experiments.models import ExperimentStatus, RunStatus
from backend.core.features.experiments.plan import metric_key, run_pipeline
from backend.core.features.experiments.store import ExperimentStore
from backend.core.features.sweeps.ports import TrialLauncher
from backend.core.pipeline.engine.run_insights import run_status, training_step

logger = logging.getLogger(__name__)

POLL_SECONDS = 5.0
FAILED_RUNS_LIMIT = 3
RUN_FAILED = {"failed", "cancelled", "interrupted"}


def _final(step: dict[str, Any]) -> dict[str, Any]:
    """The metrics and training time a finished training step reported; a metric that is not a finite number is left
    out, since it cannot be averaged."""
    metrics = {
        metric_key(k): float(v)
        for k, v in (step.get("metrics") or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }
    return {"metrics": metrics, "wall_seconds": step.get("train_seconds")}


class ExperimentRunner:
    """Drives one experiment; ``lock`` is shared with the service's control actions."""

    def __init__(
        self,
        experiment_id: str,
        store: ExperimentStore,
        launcher: TrialLauncher,
        lock: asyncio.Lock,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        self.experiment_id = experiment_id
        self.store = store
        self.launcher = launcher
        self.lock = lock
        self.poll_seconds = poll_seconds

    async def run(self) -> None:
        """Tick until the experiment ends; an unexpected error fails it (logged) rather than leaving it running."""
        try:
            while await self.tick():
                await asyncio.sleep(self.poll_seconds)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Experiment %s failed", self.experiment_id)
            await self.store.set_status(self.experiment_id, ExperimentStatus.FAILED, ended=True)

    async def tick(self) -> bool:
        """One round; False once the experiment has ended."""
        async with self.lock:
            experiment = await self.store.get(self.experiment_id, None)
            if experiment["status"] not in (ExperimentStatus.RUNNING, ExperimentStatus.PAUSED):
                return False
            for run in await self.store.runs(self.experiment_id):
                if run["status"] == RunStatus.RUNNING:
                    await self._watch(run)
            if experiment["status"] == ExperimentStatus.PAUSED:
                return True
            if await self._ended():
                return False
            await self._start_runs(experiment)
            return True

    async def _watch(self, run: dict[str, Any]) -> None:
        snapshot = await self.launcher.snapshot(str(run["execution_id"]))
        now = datetime.now(UTC)
        if snapshot is None:
            changes = {"status": RunStatus.FAILED, "error": "The run is gone from the run history", "ended_at": now}
            await self.store.update_run(self.experiment_id, run["number"], **changes)
            return
        step = training_step(snapshot) or {}
        status = run_status(snapshot.get("status"))
        if status == "completed":
            changes = {"status": RunStatus.COMPLETED, "ended_at": now, **_final(step)}
        elif status in RUN_FAILED:
            error = step.get("error") or snapshot.get("error") or f"The run was {status}"
            changes = {"status": RunStatus.FAILED, "error": str(error), "ended_at": now}
        else:
            return
        await self.store.update_run(self.experiment_id, run["number"], **changes)

    async def _ended(self) -> bool:
        runs = await self.store.runs(self.experiment_id)
        states = [r["status"] for r in runs]
        completed = states.count(RunStatus.COMPLETED)
        if not completed and states.count(RunStatus.FAILED) >= FAILED_RUNS_LIMIT:
            await stop_runs(self.store, self.launcher, runs)
        elif RunStatus.QUEUED in states or RunStatus.RUNNING in states:
            return False
        final = ExperimentStatus.COMPLETED if completed else ExperimentStatus.FAILED
        await self.store.set_status(self.experiment_id, final, ended=True)
        logger.info("Experiment %s %s: %d of %d runs completed", self.experiment_id, final, completed, len(runs))
        return True

    async def _start_runs(self, experiment: dict[str, Any]) -> None:
        runs = await self.store.runs(self.experiment_id)
        free = experiment["parallel_runs"] - sum(1 for r in runs if r["status"] == RunStatus.RUNNING)
        for run in [r for r in runs if r["status"] == RunStatus.QUEUED][: max(0, free)]:
            now = datetime.now(UTC)
            try:
                execution_id = await self.launcher.start(
                    run_pipeline(experiment, run), experiment["project_id"], experiment["created_by_id"]
                )
            except (LookupError, ValueError, RuntimeError) as exc:  # a deleted graph or dataset, a refused run
                logger.error("Experiment %s could not start run %d: %s", self.experiment_id, run["number"], exc)
                changes = {"status": RunStatus.FAILED, "error": str(exc), "started_at": now, "ended_at": now}
            else:
                changes = {"status": RunStatus.RUNNING, "execution_id": execution_id, "started_at": now}
            await self.store.update_run(self.experiment_id, run["number"], **changes)


async def stop_runs(store: ExperimentStore, launcher: TrialLauncher, runs: list[dict[str, Any]]) -> None:
    """Stop the live runs and drop the queued ones; finished runs keep their results."""
    for run in runs:
        if run["status"] == RunStatus.RUNNING:
            await launcher.control(str(run["execution_id"]), "stop")
        if run["status"] in (RunStatus.RUNNING, RunStatus.QUEUED):
            await store.update_run(
                run["experiment_id"], run["number"], status=RunStatus.STOPPED, ended_at=datetime.now(UTC)
            )
