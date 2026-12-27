"""Training area of the demo: a recipe on the sample dataset and a stopped sweep over it, from the sweeps examples."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.api.schemas.recipes import RecipeWrite
from backend.api.schemas.sweeps import SWEEP_TRIALS_EXAMPLE, Sweep
from backend.controllers.recipe_controller import RecipeController
from backend.core.features.sweeps import get_sweep_store
from backend.core.features.sweeps.models import SweepStatus, TrialStatus
from backend.seed.context import SeedContext

logger = logging.getLogger(__name__)

SWEEP_NAME = "learning rate × batch"
# The example also searches the LoRA rank, which does nothing for the demo's image model (ISS-0462).
SWEPT_SETTINGS = ("learning_rate", "batch_size")
TRIAL_MINUTES = 20  # the spacing of the trials' times


def seed_recipe(ctx: SeedContext, recipes: RecipeController) -> None:
    """The recipe the sweep tunes: the example's name and settings on the demo dataset and graph."""
    example = RecipeWrite.EXAMPLE
    record = recipes.store.create(
        str(example["name"]),
        dict(example["settings"] or {}),
        {
            "model_graph_id": ctx.graph_id,
            "graph_revision": None,
            "dataset_id": ctx.dataset["id"],
            "dataset_version": str(ctx.dataset.get("version") or "v1"),
        },
        ctx.project_id,
    )
    ctx.recipe = record
    ctx.count("recipes")


async def seed_sweep(ctx: SeedContext) -> None:
    """The example sweep and its eighteen trials, stopped: trials the example shows as running are stopped with the
    epochs they had reached, so no controller picks the sweep up."""
    if ctx.recipe is None:
        raise ValueError("The sweep needs the recipe first")
    example = Sweep.EXAMPLE
    space: list[dict[str, Any]] = [p for p in example["search_space"] if p["key"] in SWEPT_SETTINGS]
    store = get_sweep_store()
    created = await store.create(
        ctx.project_id,
        {
            "name": SWEEP_NAME,
            "recipe_id": ctx.recipe["id"],
            "recipe_revision": ctx.recipe["revision"],
            "strategy": example["strategy"],
            "objective": example["objective"],
            "search_space": space,
            "pruner": example["pruner"],
            "max_trials": example["max_trials"],
            "parallel_trials": example["parallel_trials"],
            "created_by_id": ctx.user_id,
            "created_by_name": ctx.user_name,
        },
    )
    start = datetime.now(UTC) - timedelta(minutes=TRIAL_MINUTES * len(SWEEP_TRIALS_EXAMPLE))
    for i, trial in enumerate(SWEEP_TRIALS_EXAMPLE):
        number = int(trial["number"])
        params = {key: trial["params"][key] for key in SWEPT_SETTINGS}
        await store.add_trial(created["id"], number, params, int(trial["epochs_total"]))
        status = TrialStatus.STOPPED if trial["status"] == "running" else TrialStatus(trial["status"])
        began = start + timedelta(minutes=TRIAL_MINUTES * i)
        await store.update_trial(
            created["id"],
            number,
            status=status,
            epochs_completed=trial["epochs_completed"],
            objective_value=trial["objective_value"],
            started_at=began,
            ended_at=began + timedelta(minutes=TRIAL_MINUTES),
        )
    await store.set_status(created["id"], SweepStatus.STOPPED, ended=True)
    ctx.count("sweeps")
    ctx.count("sweep_trials", len(SWEEP_TRIALS_EXAMPLE))
