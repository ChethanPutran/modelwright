"""The loop that drives one sweep: start trials, watch them, prune, finish.

Every ``POLL_SECONDS`` a ``tick`` (under the sweep's lock, shared with pause/resume/stop):

1. reads each live trial's execution: per-epoch objective values and epochs done; a finished run completes the trial
   with its last objective value, a failed, cancelled or lost run fails it; the median pruner stops a running trial
   that falls behind (its run is stopped);
2. unless the sweep is paused, starts trials up to ``parallel_trials`` until ``max_trials`` (or the grid's end);
3. ends the sweep: completed when every trial finished, failed when ``FAILED_TRIALS_LIMIT`` trials failed before any
   completed.

Trials are pipeline executions of the recipe's training step with the trial's parameters laid over the recipe's
settings, so they run on the scheduler and workers like any run and honour run pause/stop.
"""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import UTC, datetime
from typing import Any

from backend.core.features.sweeps import pruner, space
from backend.core.features.sweeps.models import LIVE_TRIAL, Parameter, Strategy, SweepStatus, TrialStatus
from backend.core.features.sweeps.ports import PipelineSource, RecipeSource, SweepNotify, TrialLauncher
from backend.core.features.sweeps.store import SweepStore
from backend.core.pipeline.engine.run_insights import run_status, training_step

logger = logging.getLogger(__name__)

POLL_SECONDS = 5.0
FAILED_TRIALS_LIMIT = 3
RUN_FAILED = {"failed", "cancelled", "interrupted"}


def trial_pipeline_name(sweep: dict[str, Any], number: int) -> str:
    return f"{sweep['name']} · trial {number}"


class SweepRunner:
    """Drives one sweep; ``lock`` is shared with the service's control actions."""

    def __init__(
        self,
        sweep_id: str,
        store: SweepStore,
        launcher: TrialLauncher,
        recipes: RecipeSource,
        lock: asyncio.Lock,
        poll_seconds: float = POLL_SECONDS,
        notify: SweepNotify | None = None,
        pipelines: PipelineSource | None = None,
    ) -> None:
        self.notify = notify
        self.pipelines = pipelines
        self.sweep_id = sweep_id
        self.store = store
        self.launcher = launcher
        self.recipes = recipes
        self.lock = lock
        self.poll_seconds = poll_seconds

    async def run(self) -> None:
        """Tick until the sweep ends; an unexpected error fails the sweep (logged) rather than leaving it running."""
        try:
            while await self.tick():
                await asyncio.sleep(self.poll_seconds)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Sweep %s failed", self.sweep_id)
            await self.store.set_status(self.sweep_id, SweepStatus.FAILED, ended=True)
            await self._announce("failed", "the sweep stopped on an unexpected error; see the server log")

    async def tick(self) -> bool:
        """One round; False once the sweep has ended."""
        async with self.lock:
            sweep = await self.store.get(self.sweep_id, None)
            if SweepStatus(sweep["status"]) not in (SweepStatus.RUNNING, SweepStatus.PAUSED):
                return False
            trials = await self.store.trials(self.sweep_id)
            for trial in trials:
                if trial["status"] in LIVE_TRIAL and trial["execution_id"]:
                    await self._watch(sweep, trial, trials)
            trials = await self.store.trials(self.sweep_id)
            if sweep["status"] == SweepStatus.PAUSED:
                return True
            if await self._maybe_end(sweep, trials):
                return False
            await self._start_trials(sweep, trials)
            return True

    # ------------------------------------------------------------ watching

    async def _watch(self, sweep: dict[str, Any], trial: dict[str, Any], trials: list[dict[str, Any]]) -> None:
        number, execution_id = trial["number"], str(trial["execution_id"])
        snapshot = await self.launcher.snapshot(execution_id)
        now = datetime.now(UTC)
        if snapshot is None:
            logger.warning("Sweep %s trial %d: run %s is gone", self.sweep_id, number, execution_id)
            await self.store.update_trial(self.sweep_id, number, status=TrialStatus.FAILED, ended_at=now)
            return
        step = training_step(snapshot) or {}
        series = step.get("metric_series") or []
        metric = sweep["objective"]["metric"]
        values = pruner.epoch_values(series, metric)
        progress = {
            "intermediate_values": values,
            "epochs_completed": pruner.epochs_completed(series),
            "objective_value": pruner.last_value(series, metric),
        }
        status = run_status(snapshot.get("status"))
        if status == "completed":
            await self.store.update_trial(self.sweep_id, number, status=TrialStatus.COMPLETED, ended_at=now, **progress)
        elif status in RUN_FAILED:
            await self.store.update_trial(self.sweep_id, number, status=TrialStatus.FAILED, ended_at=now, **progress)
        elif self._prune(sweep, trial, values, trials):
            await self.launcher.control(execution_id, "stop")
            await self.store.update_trial(self.sweep_id, number, status=TrialStatus.PRUNED, ended_at=now, **progress)
            logger.info("Sweep %s pruned trial %d at epoch %d", self.sweep_id, number, max(values))
        else:
            await self.store.update_trial(self.sweep_id, number, status=TrialStatus.RUNNING, **progress)

    @staticmethod
    def _prune(
        sweep: dict[str, Any], trial: dict[str, Any], values: dict[int, float], trials: list[dict[str, Any]]
    ) -> bool:
        if sweep["pruner"].get("kind") != "median":
            return False
        others = [t["intermediate_values"] for t in trials if t["number"] != trial["number"]]
        maximize = sweep["objective"]["direction"] == "maximize"
        return pruner.should_prune(values, others, maximize, int(sweep["pruner"].get("warmup_epochs") or 0))

    # ------------------------------------------------------------ starting and ending

    async def _maybe_end(self, sweep: dict[str, Any], trials: list[dict[str, Any]]) -> bool:
        live = [t for t in trials if t["status"] in LIVE_TRIAL]
        completed = sum(1 for t in trials if t["status"] == TrialStatus.COMPLETED)
        failed = sum(1 for t in trials if t["status"] == TrialStatus.FAILED)
        if failed >= FAILED_TRIALS_LIMIT and not completed:
            await self._fail(trials, f"{failed} trials failed and none completed")
            return True
        exhausted = len(trials) >= sweep["max_trials"] or self._next_params(sweep, trials) is None
        if exhausted and not live:
            final = SweepStatus.COMPLETED if completed else SweepStatus.FAILED
            await self.store.set_status(self.sweep_id, final, ended=True)
            logger.info("Sweep %s %s after %d trials", self.sweep_id, final, len(trials))
            if final == SweepStatus.COMPLETED:
                await self._announce("completed", f"{completed} of {len(trials)} trials completed")
            else:
                await self._announce("failed", f"none of {len(trials)} trials completed")
            return True
        return False

    def _next_params(self, sweep: dict[str, Any], trials: list[dict[str, Any]]) -> dict[str, Any] | None:
        parameters = [Parameter.from_dict(p) for p in sweep["search_space"]]
        number = len(trials) + 1
        strategy = Strategy(sweep["strategy"])
        if strategy is Strategy.GRID:
            return space.grid_point(parameters, number - 1)
        rng = random.Random(f"{self.sweep_id}:{number}")
        if strategy is Strategy.RANDOM:
            return space.random_point(parameters, rng)
        finished = [
            (t["params"], float(t["objective_value"]))
            for t in trials
            if t["status"] == TrialStatus.COMPLETED and t["objective_value"] is not None
        ]
        pruned = [t["params"] for t in trials if t["status"] == TrialStatus.PRUNED]
        maximize = sweep["objective"]["direction"] == "maximize"
        return space.tpe_point(parameters, finished, pruned, maximize, rng)

    async def _start_trials(self, sweep: dict[str, Any], trials: list[dict[str, Any]]) -> None:
        running = sum(1 for t in trials if t["status"] in LIVE_TRIAL)
        if running >= sweep["parallel_trials"] or len(trials) >= sweep["max_trials"]:
            return
        recipe = await self._recipe(sweep)
        if recipe is None:
            return
        while running < sweep["parallel_trials"] and len(trials) < sweep["max_trials"]:
            params = self._next_params(sweep, trials)
            if params is None:
                return
            trials.append(await self._start(sweep, recipe, len(trials) + 1, params))
            running += 1

    async def _recipe(self, sweep: dict[str, Any]) -> dict[str, Any] | None:
        """The sweep's recipe at the revision it was created on. Recipes keep every revision in full (D22 §4.5), so a
        recipe saved again after the sweep started does not change its trials; one deleted, or a revision saved before
        revisions were kept in full, fails the sweep."""
        try:
            return await asyncio.to_thread(
                self.recipes.recipe_at, sweep["recipe_id"], sweep["project_id"], int(sweep["recipe_revision"])
            )
        except LookupError:
            reason = "its recipe was deleted"
        except ValueError as exc:
            reason = f"revision {sweep['recipe_revision']} of its recipe can no longer be read ({exc})"
        await self._fail(await self.store.trials(self.sweep_id), reason)
        return None

    async def _fail(self, trials: list[dict[str, Any]], reason: str) -> None:
        """End the sweep as failed; its live trials' runs are stopped."""
        for trial in trials:
            if trial["status"] in LIVE_TRIAL and trial["execution_id"]:
                await self.launcher.control(str(trial["execution_id"]), "stop")
                await self.store.update_trial(
                    self.sweep_id, trial["number"], status=TrialStatus.STOPPED, ended_at=datetime.now(UTC)
                )
        await self.store.set_status(self.sweep_id, SweepStatus.FAILED, ended=True)
        logger.error("Sweep %s failed: %s", self.sweep_id, reason)
        await self._announce("failed", reason)

    async def _announce(self, outcome: str, text: str) -> None:
        """Tell whoever started the sweep how it ended (a failed notification is logged by the notifier)."""
        if self.notify is not None:
            await self.notify(await self.store.get(self.sweep_id, None), outcome, text)

    async def _start(
        self, sweep: dict[str, Any], recipe: dict[str, Any], number: int, params: dict[str, Any]
    ) -> dict[str, Any]:
        settings = {**(recipe.get("settings") or {}), **params}
        epochs = int(settings.get("num_epochs") or 1)
        trial = await self.store.add_trial(self.sweep_id, number, params, epochs)
        try:
            name = trial_pipeline_name(sweep, number)
            if sweep.get("pipeline_id") and self.pipelines is not None:
                self.recipes.validate(settings)
                pipeline = await self.pipelines.trial_pipeline(
                    str(sweep["pipeline_id"]), int(sweep["pipeline_revision"]), sweep["project_id"], recipe, params, name
                )
            else:
                pipeline = await asyncio.to_thread(self.recipes.pipeline, recipe, self.recipes.validate(settings), name)
            pipeline["origin"] = {**(pipeline.get("origin") or {}), "sweep": {"id": self.sweep_id, "trial": number}}
            execution_id = await self.launcher.start(pipeline, sweep["project_id"], sweep["created_by_id"])
        except (LookupError, ValueError, RuntimeError) as exc:  # bad settings, unknown dataset, refused run
            logger.error("Sweep %s could not start trial %d: %s", self.sweep_id, number, exc)
            await self.store.update_trial(self.sweep_id, number, status=TrialStatus.FAILED, ended_at=datetime.now(UTC))
            return {**trial, "status": TrialStatus.FAILED}
        changes = {"status": TrialStatus.RUNNING, "execution_id": execution_id, "started_at": datetime.now(UTC)}
        await self.store.update_trial(self.sweep_id, number, **changes)
        logger.info("Sweep %s started trial %d as run %s: %s", self.sweep_id, number, execution_id, params)
        return {**trial, **changes}
