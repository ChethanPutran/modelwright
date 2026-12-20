"""D22 §4.1: a recipe holds settings for stages other than training, validated against each stage's catalog fields."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.controllers import recipe_controller
from backend.controllers.recipe_controller import RecipeController
from backend.core.features.training import recipes
from backend.core.features.training.recipe_check import check_recipe
from backend.core.features.training.recipes import RecipeError, RecipeStore

PROJECT = "default"


@pytest.fixture
def controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RecipeController:
    found = RecipeController(RecipeStore(tmp_path / "recipes"))
    monkeypatch.setattr(recipe_controller, "_controller", found)
    return found


def _make(controller: RecipeController, stages: dict[str, Any] | None = None) -> dict[str, Any]:
    return controller.store.create("r", {"num_epochs": 2}, {"model_name": "distilgpt2"}, PROJECT, stages)


def test_stage_settings_are_checked_against_the_catalog_fields() -> None:
    assert recipes.validate_stages({"preprocessing": {"validation_split": 0.1}, "evaluation": {}}) == {
        "preprocessing": {"validation_split": 0.1}
    }  # an empty entry is dropped
    for bad, match in (
        ({"preprocessing": {"nonsense": 1}}, "Unknown preprocessing setting"),
        ({"preprocessing": {"validation_split": 0.9}}, "outside"),
        ({"preprocessing": {"clean_method": "bogus"}}, "is not one of"),
        ({"nostage": {"x": 1}}, "Unknown stage"),
        ({"training": {"num_epochs": 1}}, "recipe's own settings"),
    ):
        with pytest.raises(RecipeError, match=match):
            recipes.validate_stages(bad)


def test_a_recipe_saved_before_stages_keeps_its_hash_and_revisions_keep_their_stages(
    controller: RecipeController,
) -> None:
    legacy = recipes.content_hash({"a": 1}, {"b": 2})
    assert (
        recipes.content_hash({"a": 1}, {"b": 2}, {}) == legacy
        and recipes.content_hash({"a": 1}, {"b": 2}, None) == legacy
    )
    record = _make(controller)
    assert record["stages"] == {} and record["sha256"] == recipes.content_hash(
        {"num_epochs": 2}, record_bindings(record)
    )
    saved = controller.store.save(
        record["id"], PROJECT, "r", {"num_epochs": 2}, record_bindings(record), {"evaluation": {"max_batches": 3}}
    )
    assert saved["revision"] == 2
    again = controller.store.save(
        record["id"], PROJECT, "r", {"num_epochs": 2}, record_bindings(record)
    )  # None keeps them
    assert again["revision"] == 2 and again["stages"] == {"evaluation": {"max_batches": 3}}
    assert controller.store.get_revision(record["id"], PROJECT, 1)["stages"] == {}
    assert controller.store.get_revision(record["id"], PROJECT, 2)["stages"] == {"evaluation": {"max_batches": 3}}


def record_bindings(record: dict[str, Any]) -> dict[str, Any]:
    return {"model_name": "distilgpt2"}  # as _make bound it (the hash covers the dict that was given)


def test_a_step_of_another_stage_takes_its_settings_from_the_recipe(controller: RecipeController) -> None:
    record = _make(controller, {"preprocessing": {"validation_split": 0.1}})
    config = {"recipe": record["id"], "recipe_revision": "latest", "validation_split": 0.3, "chunk_size_words": 50}
    resolved, binding = controller.resolve_stage(config, PROJECT, False, "preprocessing")
    assert resolved["validation_split"] == 0.1 and resolved["chunk_size_words"] == 50  # held keys only
    assert resolved["recipe_revision"] == "1" and binding == {"id": record["id"], "revision": 1, "requested": "latest"}
    # A stage the recipe holds nothing for is left alone and records no binding.
    assert controller.resolve_stage(config, PROJECT, False, "evaluation") == (config, None)


def test_the_recipe_run_evaluates_with_the_recipes_evaluation_settings(controller: RecipeController) -> None:
    record = _make(controller, {"evaluation": {"max_batches": 4}})
    controller.store.get(record["id"], PROJECT)
    pipeline = controller.pipeline_json(controller.store.get(record["id"], PROJECT), evaluate=True)
    evaluate = next(n for n in pipeline["nodes"] if n["type"] == "evaluation")
    assert evaluate["config"]["max_batches"] == 4


def test_the_check_counts_a_step_of_a_held_stage_as_a_use_and_reports_gone_settings() -> None:
    recipe = {
        "id": "rc1",
        "revision": 1,
        "settings": {},
        "stages": {"preprocessing": {"validation_split": 0.1, "retired": 1}},
    }
    document = {
        "nodes": [
            {"id": "p", "type": "preprocessing", "name": "Prep", "settings": {"recipe": "rc1"}},
            {"id": "e", "type": "evaluation", "name": "Eval", "settings": {"recipe": "rc1"}},
        ]
    }
    report = check_recipe(recipe, document)
    assert [s["node"] for s in report["steps_using_recipe"]] == ["p"]
    assert [p["node"] for p in report["problems"] if p["node"] == "e"] == ["e"]  # holds nothing for evaluation
    assert report["orphaned_stage_settings"] == {"preprocessing": ["retired"]} and not report["ok"]


def test_tidy_also_drops_stage_settings_the_stage_no_longer_accepts(controller: RecipeController) -> None:
    record = _make(controller)
    controller.store.save(
        record["id"],
        PROJECT,
        "r",
        {"num_epochs": 2},
        record_bindings(record),
        {"preprocessing": {"validation_split": 0.1, "retired": 1}},
    )
    tidied = asyncio.run(controller.tidy(record["id"], PROJECT))
    assert tidied["stages"] == {"preprocessing": {"validation_split": 0.1}} and tidied["revision"] == 3


def test_a_stage_catalog_entry_can_name_a_recipe_and_the_editor_form_lists_its_fields() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    keys = {s["id"]: {f["key"] for f in [*s.get("fields", []), *s.get("advancedFields", [])]} for s in stage_catalog()}
    assert {"recipe", "recipe_revision"} <= keys["preprocessing"] <= keys["preprocessing"] | {"x"}
    form = recipes.stage_form("preprocessing", {})
    assert form and "validation_split" in {f["key"] for f in form[0]["fields"]}
    assert "recipe" not in {f["key"] for f in form[0]["fields"]}  # a reference, never a setting


def test_an_entry_for_one_step_beats_the_entry_for_its_stage_type(controller: RecipeController) -> None:
    record = _make(
        controller,
        {
            "preprocessing": {"validation_split": 0.1, "test_split": 0.1},
            "preprocessing@prep2": {"validation_split": 0.3},
        },
    )
    config = {"recipe": record["id"], "recipe_revision": "latest"}
    first, _ = controller.resolve_stage(config, PROJECT, False, "preprocessing", "prep1")
    second, _ = controller.resolve_stage(config, PROJECT, False, "preprocessing", "prep2")
    assert (first["validation_split"], first["test_split"]) == (0.1, 0.1)  # the stage type's entry
    assert (second["validation_split"], second["test_split"]) == (0.3, 0.1)  # prep2's own value wins, the rest stays


def test_a_node_entry_is_checked_like_its_stage_and_must_name_a_step_that_exists() -> None:
    assert recipes.validate_stages({"preprocessing@prep2": {"validation_split": 0.2}})
    for bad, match in (
        ({"preprocessing@": {"validation_split": 0.2}}, "after @"),
        ({"preprocessing@a b": {"validation_split": 0.2}}, "after @"),
        ({"preprocessing@p": {"validation_split": 9}}, "outside"),
        ({"nostage@p": {"x": 1}}, "Unknown stage"),
    ):
        with pytest.raises(RecipeError, match=match):
            recipes.validate_stages(bad)
    recipe = {"id": "rc1", "revision": 1, "settings": {}, "stages": {"preprocessing@gone": {"validation_split": 0.2}}}
    document = {"nodes": [{"id": "p", "type": "preprocessing", "name": "Prep", "settings": {"recipe": "rc1"}}]}
    report = check_recipe(recipe, document)
    assert any("'gone'" in p["problem"] for p in report["problems"]) and not report["ok"]
