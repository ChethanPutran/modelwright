"""What the sweep routes call: create (validated) and list sweeps, read trials, pause/resume/stop, train the best
configuration; and the runner tasks, one per live sweep, started on create and resumed when the server starts."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime
from typing import Any

from backend.core.features.sweeps import space
from backend.core.features.sweeps.models import (
    LIVE_TRIAL,
    TERMINAL_SWEEP,
    Parameter,
    ParameterKind,
    Strategy,
    SweepError,
    SweepStateError,
    SweepStatus,
    TrialStatus,
)
from backend.core.features.sweeps.ports import PipelineSource, RecipeSource, SweepNotify, TrialLauncher
from backend.core.features.sweeps.runner import POLL_SECONDS, SweepRunner
from backend.core.features.sweeps.store import SweepStore
from backend.core.features.sweeps.views import best_trial, sweep_view, trial_view
from backend.core.pipeline.engine.run_insights import METRIC_LABELS

logger = logging.getLogger(__name__)
MAX_NAME_CHARS = 255

MAX_TRIALS = 500
MAX_PARALLEL_TRIALS = 16
ACTIONS = ("pause", "resume", "stop")


class SweepService:
    """Sweeps of a project and the runner tasks of the live ones (one service per process)."""

    def __init__(
        self,
        store: SweepStore,
        launcher: TrialLauncher,
        recipes: RecipeSource,
        poll_seconds: float = POLL_SECONDS,
        notify: SweepNotify | None = None,
        pipelines: PipelineSource | None = None,
    ) -> None:
        self.notify = notify
        self.pipelines = pipelines
        self.store = store
        self.launcher = launcher
        self.recipes = recipes
        self.poll_seconds = poll_seconds
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------ runners

    def _lock(self, sweep_id: str) -> asyncio.Lock:
        return self._locks.setdefault(sweep_id, asyncio.Lock())

    def runner(self, sweep_id: str) -> SweepRunner:
        """The runner of one sweep (tests tick it directly)."""
        return SweepRunner(
            sweep_id, self.store, self.launcher, self.recipes, self._lock(sweep_id), self.poll_seconds, self.notify,
            self.pipelines,
        )

    def _start_runner(self, sweep_id: str) -> None:
        task = self._tasks.get(sweep_id)
        if task is not None and not task.done():
            return
        task = asyncio.create_task(self.runner(sweep_id).run(), name=f"sweep-{sweep_id}")
        self._tasks[sweep_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(sweep_id, None))

    async def resume_unfinished(self) -> int:
        """Restart the runners of sweeps left running or paused by a previous process; returns how many."""
        sweeps = await self.store.unfinished()
        for sweep in sweeps:
            self._start_runner(sweep["id"])
        if sweeps:
            logger.info("Resumed %d sweep runner(s)", len(sweeps))
        return len(sweeps)

    async def shutdown(self) -> None:
        """Cancel the runner tasks (the sweeps stay running in the store and resume on the next start)."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ------------------------------------------------------------ create

    def _validate_space(self, body: dict[str, Any], settings: dict[str, Any]) -> list[dict[str, Any]]:
        strategy = Strategy(body["strategy"])
        parameters = [Parameter.from_dict(p) for p in body["search_space"]]
        space.validate_space(parameters, strategy)
        for p in parameters:
            if p.key in space.UNSEARCHABLE_KEYS:
                raise SweepError(f"{p.key} describes the data, the run's place or its bookkeeping; a sweep cannot vary it")
            if self.recipes.setting_label(p.key) is None:
                raise SweepError(f"{p.key} is not a training setting")
            probes = list(p.values) if p.kind is ParameterKind.CHOICE else [p.low, p.high]
            for value in probes:
                if p.kind is ParameterKind.INT_UNIFORM and value is not None:
                    value = int(value)
                try:
                    self.recipes.validate({**settings, p.key: value})
                except ValueError as exc:
                    raise SweepError(f"{p.key} = {value!r} is not a valid training setting: {exc}") from exc
        return [
            {
                "key": p.key,
                "label": "",
                "short_label": None,
                "kind": p.kind.value,
                "low": p.low,
                "high": p.high,
                "values": list(p.values) or None,
            }
            for p in parameters
        ]

    async def create(self, project_id: str, body: dict[str, Any], user_id: str, user_name: str) -> dict[str, Any]:
        """Validate the sweep against its recipe and the training stage, store it and start its runner."""
        recipe = await asyncio.to_thread(self.recipes.recipe, str(body["recipe_id"]), project_id)
        if not recipe.get("dataset_id"):
            raise SweepError("Bind a dataset to the recipe before sweeping it")
        if body["objective"]["metric"] not in METRIC_LABELS:
            raise SweepError(f"The objective must be one of the metrics training charts: {', '.join(METRIC_LABELS)}")
        if not 1 <= int(body["max_trials"]) <= MAX_TRIALS:
            raise SweepError(f"max_trials must be between 1 and {MAX_TRIALS}")
        if not 1 <= int(body["parallel_trials"]) <= MAX_PARALLEL_TRIALS:
            raise SweepError(f"parallel_trials must be between 1 and {MAX_PARALLEL_TRIALS}")
        if int(body["pruner"]["warmup_epochs"]) < 0:
            raise SweepError("warmup_epochs cannot be negative")
        pipeline_id = body.get("pipeline_id") or None
        pipeline_revision: int | None = None
        if pipeline_id:
            if self.pipelines is None:
                raise SweepError("Sweeping a saved pipeline is not available here")
            pipeline_revision = await self.pipelines.check(str(pipeline_id), project_id, recipe["id"])
        search_space = await asyncio.to_thread(self._validate_space, body, recipe.get("settings") or {})
        max_trials = int(body["max_trials"])
        if body["strategy"] == Strategy.GRID:
            max_trials = min(max_trials, space.grid_size([Parameter.from_dict(p) for p in search_space]))
        sweep = await self.store.create(
            project_id,
            {
                "name": str(body["name"]),
                "recipe_id": recipe["id"],
                "recipe_revision": int(recipe.get("revision") or 0),
                "pipeline_id": pipeline_id,
                "pipeline_revision": pipeline_revision,
                "strategy": str(body["strategy"]),
                "objective": {"metric": body["objective"]["metric"], "direction": body["objective"]["direction"]},
                "search_space": search_space,
                "pruner": {"kind": body["pruner"]["kind"], "warmup_epochs": int(body["pruner"]["warmup_epochs"])},
                "max_trials": max_trials,
                "parallel_trials": int(body["parallel_trials"]),
                "created_by_id": user_id,
                "created_by_name": user_name,
            },
        )
        logger.info(
            "Created sweep %s over recipe %s (%s, %d trials)", sweep["id"], recipe["id"], body["strategy"], max_trials
        )
        self._start_runner(sweep["id"])
        return await self.get(project_id, sweep["id"])

    # ------------------------------------------------------------ reads

    def _label(self, key: str) -> str | None:
        return self.recipes.setting_label(key)

    async def list_sweeps(self, project_id: str) -> list[dict[str, Any]]:
        """The project's sweeps, newest first."""
        return [
            sweep_view(s, await self.store.trials(s["id"]), self._label)
            for s in await self.store.for_project(project_id)
        ]

    async def get(self, project_id: str, sweep_id: str) -> dict[str, Any]:
        sweep = await self.store.get(sweep_id, project_id)
        return sweep_view(sweep, await self.store.trials(sweep_id), self._label)

    async def rename(self, project_id: str, sweep_id: str, name: str) -> dict[str, Any]:
        """Change the sweep's name (allowed in any state: the search itself is not touched)."""
        name = name.strip()
        if not name or len(name) > MAX_NAME_CHARS:
            raise SweepError(f"A sweep name is 1 to {MAX_NAME_CHARS} characters")
        await self.store.get(sweep_id, project_id)
        await self.store.rename(sweep_id, name)
        return await self.get(project_id, sweep_id)

    async def trials(self, project_id: str, sweep_id: str) -> list[dict[str, Any]]:
        await self.store.get(sweep_id, project_id)
        return [trial_view(t) for t in await self.store.trials(sweep_id)]

    # ------------------------------------------------------------ actions

    async def control(self, project_id: str, sweep_id: str, action: str) -> dict[str, Any]:
        """Pause (no new trials, running ones paused), resume, or stop (running trials stopped) the sweep."""
        if action not in ACTIONS:
            raise SweepError(f"Unknown action {action!r}; use pause, resume or stop")
        async with self._lock(sweep_id):
            sweep = await self.store.get(sweep_id, project_id)
            status = SweepStatus(sweep["status"])
            live = [t for t in await self.store.trials(sweep_id) if t["status"] in LIVE_TRIAL and t["execution_id"]]
            if action == "pause" and status is SweepStatus.RUNNING:
                await self.store.set_status(sweep_id, SweepStatus.PAUSED)
                for trial in live:
                    await self.launcher.control(str(trial["execution_id"]), "pause")
            elif action == "resume" and status is SweepStatus.PAUSED:
                await self.store.set_status(sweep_id, SweepStatus.RUNNING)
                for trial in live:
                    await self.launcher.control(str(trial["execution_id"]), "resume")
            elif action == "stop" and status not in TERMINAL_SWEEP:
                for trial in live:
                    await self.launcher.control(str(trial["execution_id"]), "stop")
                    await self.store.update_trial(
                        sweep_id, trial["number"], status=TrialStatus.STOPPED, ended_at=datetime.now(UTC)
                    )
                await self.store.set_status(sweep_id, SweepStatus.STOPPED, ended=True)
            else:
                raise SweepStateError(f"The sweep is {status}; it cannot {action}")
        if action == "resume":
            self._start_runner(sweep_id)
        logger.info("Sweep %s: %s", sweep_id, action)
        return await self.get(project_id, sweep_id)

    async def delete(self, project_id: str, sweep_id: str) -> dict[str, Any]:
        """Delete a finished sweep and its trials (runs its trials started are kept); a live one must be stopped first
        (``SweepStateError``). Returns the deleted sweep."""
        async with self._lock(sweep_id):
            sweep = await self.store.get(sweep_id, project_id)
            status = SweepStatus(sweep["status"])
            if status not in TERMINAL_SWEEP:
                raise SweepStateError(f"The sweep is {status}; stop it before deleting it")
            await self.store.delete(sweep_id)
        self._locks.pop(sweep_id, None)
        logger.info("Sweep %s deleted", sweep_id)
        return sweep

    async def train_best(self, project_id: str, sweep_id: str, user_id: str | None) -> str:
        """Run the recipe with the best trial's parameters (all epochs, no pruning); returns the execution id.

        Refused (``SweepStateError``) without a completed trial or when the recipe changed since the sweep."""
        sweep = await self.store.get(sweep_id, project_id)
        best = best_trial(sweep, await self.store.trials(sweep_id))
        if best is None:
            raise SweepStateError("No trial has completed with an objective value yet")
        recipe = await asyncio.to_thread(self.recipes.recipe, sweep["recipe_id"], project_id)
        if int(recipe.get("revision") or 0) != int(sweep["recipe_revision"]):
            raise SweepStateError(
                f"The recipe was saved as revision {recipe.get('revision')} after the sweep (revision "
                f"{sweep['recipe_revision']}); its best parameters may not carry over, so start a new sweep"
            )
        settings = self.recipes.validate({**(recipe.get("settings") or {}), **best["params"]})
        name = f"{sweep['name']} · best (trial {best['number']})"
        pipeline = await asyncio.to_thread(self.recipes.pipeline, recipe, settings, name)
        execution_id = await self.launcher.start(pipeline, project_id, user_id)
        logger.info(
            "Sweep %s: training the best configuration (trial %d) as run %s", sweep_id, best["number"], execution_id
        )
        return execution_id
