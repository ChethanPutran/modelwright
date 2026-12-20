"""D22 §4.4: a recipe is checked against its pipeline, not rewritten."""

from __future__ import annotations

from typing import Any

from backend.core.features.training.recipe_check import check_recipe

RECIPE = {"id": "rc1", "revision": 3, "settings": {"learning_rate": 0.001, "num_epochs": 2}}


def _doc(*nodes: dict[str, Any]) -> dict[str, Any]:
    return {"nodes": list(nodes), "edges": []}


def test_a_pipeline_that_uses_the_recipe_passes() -> None:
    report = check_recipe(RECIPE, _doc({"id": "t", "type": "training", "settings": {"recipe": "rc1"}}), 5)
    assert report["ok"] is True and report["steps_using_recipe"] == [{"node": "t", "name": None}]
    assert report["pipeline_revision"] == 5 and report["recipe_revision"] == 3


def test_changes_to_the_pipeline_are_reported_not_applied() -> None:
    doc = _doc(
        {"id": "t", "type": "training", "name": "Train", "settings": {"recipe": "rc1"}},
        {"id": "t2", "type": "training", "name": "Second", "settings": {}},
        {"id": "e", "type": "evaluation", "name": "Eval", "settings": {"recipe": "rc1"}},
    )
    report = check_recipe(RECIPE, doc)
    assert report["ok"] is False
    texts = {p["node"]: p["problem"] for p in report["problems"]}
    assert "holds no settings for this type" in texts["e"] and "no recipe" in texts["t2"]
    assert RECIPE["settings"] == {"learning_rate": 0.001, "num_epochs": 2}  # untouched


def test_a_pipeline_without_a_step_that_uses_the_recipe_is_flagged() -> None:
    report = check_recipe(RECIPE, _doc({"id": "p", "type": "preprocessing", "settings": {}}))
    assert report["ok"] is False and report["steps_using_recipe"] == []
    assert "no training step" in report["problems"][0]["problem"]


def test_settings_the_stage_no_longer_accepts_are_listed() -> None:
    old = {**RECIPE, "settings": {"learning_rate": 0.001, "removed_option": 1}}
    report = check_recipe(old, _doc({"id": "t", "type": "training", "settings": {"recipe": "rc1"}}))
    assert report["orphaned_settings"] == ["removed_option"] and report["ok"] is False
    bad = {**RECIPE, "settings": {"learning_rate": -5}}
    assert "learning_rate" in str(check_recipe(bad, _doc())["invalid_settings"])
