"""The Release stage takes a model from upstream, so the builder must offer an input to connect (ISS-0418)."""

from backend.core.pipeline.engine.stage_catalog import stage_catalog


def test_release_declares_a_model_input() -> None:
    stage = next(s for s in stage_catalog() if s["id"] == "release")
    fields = stage["fields"] + stage.get("advancedFields", [])
    model = next(f for f in fields if f["key"] == "model_path")
    assert model["type"] == "artifact"
    assert "model" in model["accept"]


def test_a_release_can_be_gated_on_an_evaluation_with_suggestions() -> None:
    """The builder suggests what a run_if can read (ISS-0502): the catalog marks the field and lists step outputs."""
    stages = {s["id"]: s for s in stage_catalog()}
    run_if = next(f for f in stages["release"]["advancedFields"] if f["key"] == "run_if")
    assert run_if["suggest"] == "step_outputs"
    evaluation = stages["evaluation"]
    assert evaluation["gatesLaterSteps"] is True
    paths = {o["path"]: o["type"] for o in evaluation["conditionOutputs"]}
    assert paths["criteria_passed"] == "boolean" and paths["metrics.macro_f1"] == "number"
    assert {"path": "target_met", "label": "Target metric reached", "type": "boolean"} in stages["training"]["conditionOutputs"]


def test_evaluation_criteria_suggest_every_metric_and_targets_include_f1() -> None:
    stages = {s["id"]: s for s in stage_catalog()}
    criteria = next(f for f in stages["evaluation"]["fields"] if f["key"] == "criteria")
    names = {s["value"] for s in criteria["suggestions"]}
    assert {"accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1", "rmse", "perplexity"} <= names
    target = next(f for f in stages["training"]["advancedFields"] if f["key"] == "target_metric")
    assert {"val_macro_f1", "val_r2"} <= {o["value"] for o in target["options"]}
