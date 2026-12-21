"""D22 phase 2: a training step on a pipeline names a recipe, resolved when the run starts."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.common.enums import JobPriority
from backend.controllers import recipe_controller
from backend.controllers.pipeline_controller import PipelineController
from backend.controllers.recipe_controller import RecipeController
from backend.core.features.training.recipes import RecipeError, RecipeStore

PROJECT = "default"


@pytest.fixture
def recipes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RecipeController:
    controller = RecipeController(RecipeStore(tmp_path / "recipes"))
    monkeypatch.setattr(recipe_controller, "_controller", controller)
    monkeypatch.setattr(RecipeController, "_dataset", staticmethod(lambda _id, _p: {"path": "/data/corpus.jsonl"}))
    return controller


def _make(recipes: RecipeController, **settings: Any) -> dict[str, Any]:
    return recipes.store.create("r", settings, {"model_name": "distilgpt2", "dataset_id": "ds1"}, PROJECT)


def test_revisions_keep_their_content_so_one_can_be_pinned(recipes: RecipeController) -> None:
    record = _make(recipes, num_epochs=2)
    recipes.store.save(record["id"], PROJECT, "r", {"num_epochs": 5}, {"model_name": "gpt2"})
    old = recipes.store.get_revision(record["id"], PROJECT, 1)
    assert old["revision"] == 1 and old["settings"] == {"num_epochs": 2} and old["model_name"] == "distilgpt2"
    assert recipes.store.get_revision(record["id"], PROJECT, "latest")["settings"] == {"num_epochs": 5}
    assert recipes.store.get_revision(record["id"], PROJECT, "2")["revision"] == 2
    with pytest.raises(RecipeError, match="no revision 9"):
        recipes.store.get_revision(record["id"], PROJECT, 9)
    with pytest.raises(RecipeError, match="'latest' or a number"):
        recipes.store.get_revision(record["id"], PROJECT, "newest")


def test_a_revision_saved_before_content_was_kept_cannot_be_pinned(recipes: RecipeController) -> None:
    record = _make(recipes)
    record["revisions"] = [{"revision": 1, "sha256": record["sha256"], "saved_at": "x"}]
    record["revision"] = 2
    recipes.store._write(record)
    with pytest.raises(RecipeError, match="before revisions were kept in full"):
        recipes.store.get_revision(record["id"], PROJECT, 1)


def test_resolve_stage_applies_the_recipe_and_records_the_binding(recipes: RecipeController) -> None:
    record = _make(recipes, num_epochs=2, learning_rate=0.001)
    stage = {"recipe": record["id"], "recipe_revision": "latest", "num_epochs": 9, "output_model_path": "var/out"}
    config, binding = recipes.resolve_stage(stage, PROJECT, has_upstream=False)
    assert config["num_epochs"] == 2 and config["learning_rate"] == 0.001  # the recipe wins on what it holds
    assert config["model_name"] == "distilgpt2" and config["dataset_path"] == "/data/corpus.jsonl"
    assert config["output_model_path"] == "var/out"  # what the recipe does not hold stays
    assert config["recipe_revision"] == "1"  # the resolved revision, so a re-run repeats it
    assert binding == {"id": record["id"], "revision": 1, "requested": "latest"}
    assert recipes.resolve_stage({"num_epochs": 3}, PROJECT, False) == ({"num_epochs": 3}, None)


def test_a_dataset_wired_from_an_upstream_step_wins_over_the_recipes(recipes: RecipeController) -> None:
    record = _make(recipes)
    config, _ = recipes.resolve_stage({"recipe": record["id"]}, PROJECT, has_upstream=True)
    assert "dataset_path" not in config  # the artifact resolver fills it from the upstream step
    own, _ = recipes.resolve_stage({"recipe": record["id"], "dataset_path": "/mine"}, PROJECT, has_upstream=True)
    assert own["dataset_path"] == "/data/corpus.jsonl"  # an explicit path on the step is replaced like any recipe key


def test_latest_follows_the_recipe_and_a_pinned_revision_does_not(recipes: RecipeController) -> None:
    record = _make(recipes, num_epochs=2)
    recipes.store.save(record["id"], PROJECT, "r", {"num_epochs": 7}, {"model_name": "distilgpt2", "dataset_id": "ds1"})
    latest, used_latest = recipes.resolve_stage({"recipe": record["id"]}, PROJECT, False)
    pinned, used_pinned = recipes.resolve_stage({"recipe": record["id"], "recipe_revision": "1"}, PROJECT, False)
    assert latest["num_epochs"] == 7 and used_latest is not None and used_latest["revision"] == 2
    assert pinned["num_epochs"] == 2 and used_pinned == {"id": record["id"], "revision": 1, "requested": "1"}


def test_an_unknown_recipe_or_revision_fails_with_a_readable_message(recipes: RecipeController) -> None:
    with pytest.raises(RecipeError, match="Unknown recipe"):
        recipes.resolve_stage({"recipe": "rc_000000000000"}, PROJECT, False)
    record = _make(recipes)
    with pytest.raises(RecipeError, match="no revision 4"):
        recipes.resolve_stage({"recipe": record["id"], "recipe_revision": "4"}, PROJECT, False)


class _Orchestrator:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def _execute_pipeline(self, pipeline: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"pipeline": pipeline, **kwargs})
        return {"execution_id": "e1", "pipeline_id": pipeline.id, "status": "started"}


@pytest.mark.asyncio
async def test_the_canvas_run_resolves_the_recipe_drops_the_prebuilt_job_and_records_the_binding(
    recipes: RecipeController,
) -> None:
    record = _make(recipes, num_epochs=4)
    orchestrator = _Orchestrator()
    document = {
        "name": "p",
        "nodes": [
            {
                "id": "train",
                "type": "training",
                "name": "Train",
                "job_id": "not-a-job",
                "config": {"recipe": record["id"], "num_epochs": 1},
            }
        ],
        "edges": [],
    }
    await PipelineController(orchestrator).execute_pipeline_definition(  # type: ignore[arg-type]
        document, user_id="u", priority=JobPriority.NORMAL, project_id=PROJECT, origin={"pipeline_revision": 3}
    )
    call = orchestrator.calls[0]
    node = call["definition"]["nodes"][0]
    assert "job_id" not in node and node["config"]["num_epochs"] == 4 and node["config"]["recipe_revision"] == "1"
    assert call["origin"] == {
        "recipe": {"id": record["id"], "revision": 1, "requested": "latest"},
        "pipeline_revision": 3,
    }
    assert call["pipeline"].nodes["train"].job.config.num_epochs == 4  # the step was built from the resolved config


@pytest.mark.asyncio
async def test_a_run_without_a_recipe_is_unchanged(recipes: RecipeController) -> None:
    orchestrator = _Orchestrator()
    document = {"name": "p", "nodes": [{"id": "train", "type": "training", "config": {"num_epochs": 3}}], "edges": []}
    await PipelineController(orchestrator).execute_pipeline_definition(  # type: ignore[arg-type]
        document, user_id="u", priority=JobPriority.NORMAL, project_id=PROJECT
    )
    assert orchestrator.calls[0]["definition"] == document and orchestrator.calls[0]["origin"] == {}


def test_tidy_drops_settings_the_stage_no_longer_accepts_in_a_new_revision(recipes: RecipeController) -> None:
    record = recipes.store.create("r", {"num_epochs": 2, "retired_setting": 1}, {"model_name": "distilgpt2"}, PROJECT)
    tidied = asyncio.run(recipes.tidy(record["id"], PROJECT))
    assert tidied["revision"] == record["revision"] + 1
    assert tidied["settings"] == {"num_epochs": 2}
    assert tidied["model_name"] == "distilgpt2"  # bindings are kept
    again = asyncio.run(recipes.tidy(record["id"], PROJECT))
    assert again["revision"] == tidied["revision"]  # nothing to drop: no new revision


def test_a_sweep_trials_overrides_beat_the_recipe_for_their_keys(recipes: RecipeController) -> None:
    record = _make(recipes, num_epochs=2, learning_rate=0.001)
    config = {"recipe": record["id"], "recipe_revision": "1", "recipe_overrides": {"learning_rate": 0.1}}
    resolved, binding = recipes.resolve_stage(config, PROJECT, has_upstream=False)
    assert resolved["learning_rate"] == 0.1 and resolved["num_epochs"] == 2
    assert "recipe_overrides" not in resolved and binding == {"id": record["id"], "revision": 1, "requested": "1"}


def test_a_trial_of_a_saved_pipeline_pins_the_recipe_and_leaves_other_steps_alone() -> None:
    from backend.controllers import sweep_adapters

    document = {
        "nodes": [
            {"id": "p", "type": "preprocessing", "name": "Prep", "settings": {"x": 1}},
            {"id": "t", "type": "training", "name": "Train", "settings": {"recipe": "rc1"}},
        ],
        "edges": [{"source": "p", "target": "t"}],
    }

    class Store:
        async def get_revision(self, project: str, pipeline: str, revision: int) -> dict[str, Any]:
            return {"revision": revision, "document": document}

    import backend.controllers.sweep_adapters as module

    original = module.get_workspace_store
    module.get_workspace_store = lambda: Store()  # type: ignore[assignment]
    try:
        out = asyncio.run(
            sweep_adapters.WorkspacePipelineSource().trial_pipeline(
                "pl1", 3, PROJECT, {"id": "rc1", "revision": 2}, {"learning_rate": 0.1}, "trial 1"
            )
        )
    finally:
        module.get_workspace_store = original  # type: ignore[assignment]
    by_id = {n["id"]: n for n in out["nodes"]}
    assert by_id["t"]["config"] == {"recipe": "rc1", "recipe_revision": "2", "recipe_overrides": {"learning_rate": 0.1}}
    assert by_id["p"]["config"] == {"x": 1}
    assert out["origin"] == {"pipeline_id": "pl1", "pipeline_revision": 3}


def test_a_training_step_shows_its_data_model_and_recipe_and_not_hyperparameters() -> None:
    from backend.core.features.training import step_recipe
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    keys = step_recipe.step_keys()
    assert {"dataset_path", "model_name", "model_graph", "recipe", "recipe_revision", "run_if"} <= keys
    assert not keys & {"num_epochs", "learning_rate", "batch_size", "optimizer"}
    assert "inspector" not in training  # the inspector shows the step's own fields
    assert [s["id"] for s in stage_catalog() if s.get("stepFields")] == ["training"]


def test_hyperparameters_on_an_old_training_step_move_into_a_new_recipe(recipes: RecipeController) -> None:
    from backend.core.features.training import step_recipe

    def create(name: str, settings: dict[str, Any]) -> dict[str, Any]:
        return recipes.store.create(name, settings, {}, PROJECT)

    named = _make(recipes)
    document = {
        "nodes": [
            {"id": "prep", "type": "preprocessing", "settings": {"lowercase": True}},
            {"id": "train", "type": "training", "name": "Train",
             "settings": {"model_name": "gpt2", "num_epochs": 7, "learning_rate": 0.01, "run_if": "", "batch_size": None}},
            {"id": "named", "type": "training", "settings": {"recipe": named["id"], "num_epochs": 4}},
            {"id": "bare", "type": "training", "settings": {"model_name": "gpt2"}},
        ],
        "edges": [],
    }
    moved, created = step_recipe.move_to_recipes(document, "lm", create)
    assert len(created) == 1
    nodes = {n["id"]: n for n in moved["nodes"]}
    assert nodes["train"]["settings"] == {"model_name": "gpt2", "run_if": "", "recipe": created[0], "recipe_revision": "latest"}
    recipe = recipes.store.get(created[0], PROJECT)
    assert recipe["name"] == "lm · Train" and recipe["settings"] == {"num_epochs": 7, "learning_rate": 0.01}
    # a step that names a recipe, one with nothing to move and other stages are left as they were
    assert nodes["named"] == document["nodes"][2] and nodes["bare"] == document["nodes"][3]
    assert nodes["prep"] == document["nodes"][0]
    # saving again moves nothing: the step holds no hyperparameters any more
    assert step_recipe.move_to_recipes(moved, "lm", create) == (moved, [])


def test_values_a_recipe_refuses_stay_on_the_step(recipes: RecipeController) -> None:
    from backend.core.features.training import step_recipe

    document = {"nodes": [{"id": "t", "type": "training", "settings": {"num_epochs": -3}}], "edges": []}
    moved, created = step_recipe.move_to_recipes(
        document, "lm", lambda n, s: recipes.store.create(n, s, {}, PROJECT)
    )
    assert (moved, created) == (document, [])
