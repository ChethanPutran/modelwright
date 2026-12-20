"""D22 phase 3: two runs compared step by step."""

from __future__ import annotations

from typing import Any

from backend.api.schemas.runs import RunDiff
from backend.core.pipeline.engine import fingerprints, run_diff


def _step(node_id: str, depends_on: list[str], **settings: Any) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "name": node_id.title(),
        "type": "model_training" if node_id == "train" else "data_processing",
        "settings": settings,
        "config_hash": fingerprints.config_hash(settings),
        "depends_on": depends_on,
    }


def _run(execution_id: str, steps: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"execution_id": execution_id, "run_number": 1, "steps": steps, **extra}


def test_the_changed_step_is_named_and_its_downstream_steps_inherit() -> None:
    a = _run("a", [_step("prep", [], lowercase=True), _step("train", ["prep"], lr=0.001), _step("eval", ["train"])])
    b = _run("b", [_step("prep", [], lowercase=True), _step("train", ["prep"], lr=0.0005), _step("eval", ["train"])])
    diff = run_diff.diff_runs(a, b)
    assert diff["first_changed"] == "train"
    assert {s["node_id"]: s["status"] for s in diff["steps"]} == {
        "prep": "same",
        "train": "changed",
        "eval": "inherited",
    }
    train = next(s for s in diff["steps"] if s["node_id"] == "train")
    assert train["changes"] == [{"key": "lr", "a": 0.001, "b": 0.0005}]
    RunDiff.model_validate(diff)


def test_identical_runs_have_no_first_changed_step() -> None:
    steps = [_step("prep", [], x=1), _step("train", ["prep"], lr=0.1)]
    diff = run_diff.diff_runs(_run("a", steps), _run("b", steps))
    assert diff["first_changed"] is None and {s["status"] for s in diff["steps"]} == {"same"}


def test_added_and_removed_steps_and_the_origin() -> None:
    a = _run("a", [_step("prep", [], x=1)], pipeline_revision=2, recipe_binding={"id": "rc_1", "revision": 1})
    b = _run("b", [_step("prep", [], x=1), _step("train", ["prep"], lr=0.1)], pipeline_revision=3)
    diff = run_diff.diff_runs(a, b)
    assert {s["node_id"]: s["status"] for s in diff["steps"]} == {"prep": "same", "train": "added"}
    assert diff["first_changed"] == "train"
    assert diff["a"]["pipeline_revision"] == 2 and diff["b"]["pipeline_revision"] == 3
    assert diff["a"]["recipe_binding"]["revision"] == 1 and diff["b"]["recipe_binding"] is None
    assert run_diff.diff_runs(b, a)["steps"][1]["status"] == "removed"


def test_credentials_are_not_listed_in_the_changes() -> None:
    changes = run_diff.setting_changes({"api_key": "one", "lr": 1}, {"api_key": "two", "lr": 2})
    assert changes == [{"key": "lr", "a": 1, "b": 2}]
