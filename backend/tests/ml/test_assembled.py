"""A run assembled from components (D29 §5): checked, trained, saved, resumed, and set up from a training step."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load_file

from backend.core.engines.ml import components
from backend.core.engines.ml.components import COMPONENTS, ComponentError, ComponentSpec
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.assembled import Assembly, Choice, train_assembled
from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.engines.ml.training.programs import ProgramError, ProgramParams

from .points_components import Points, write_points

TEST_COMPONENTS = (
    ("points", "source", "Points"),
    ("centre", "preprocess", "Scale"),
    ("two_layers", "model", "Classifier"),
)


@pytest.fixture(autouse=True)
def registered() -> Iterator[None]:
    for name, kind, cls in TEST_COMPONENTS:
        COMPONENTS.register(name, ComponentSpec(name, kind, cls, f"{Points.__module__}:{cls}"))  # type: ignore[arg-type]
    yield
    for name, _, _ in TEST_COMPONENTS:
        COMPONENTS.unregister(name)


def _assembly(**changes: Any) -> Assembly:
    chosen: dict[str, Any] = {
        "source": Choice("points"),
        "preprocess": [Choice("centre")],
        "model": Choice("two_layers", {"width": 16}),
        "loss": Choice("cross_entropy"),
        "metrics": [Choice("accuracy")],
    }
    return Assembly(**(chosen | changes))


def _params(data: str, out: Path, **extra: Any) -> ProgramParams:
    settings: dict[str, Any] = {
        "num_epochs": 8,
        "batch_size": 8,
        "learning_rate": 0.05,
        "device": "cpu",
        "validation_split": 0.25,
    }
    return ProgramParams(program="assembled", dataset_path=data, output_dir=str(out), **(settings | extra))


def test_it_learns_and_saves_what_rebuilds_the_run(tmp_path: Path) -> None:
    data = write_points(tmp_path / "points.txt")
    result = train_assembled(_assembly(), _params(data, tmp_path / "out"))
    assert result["metrics"]["final_accuracy"] > 0.8
    described = json.loads((tmp_path / "out" / "pipeline.json").read_text(encoding="utf-8"))
    assert described["model"]["options"] == {"width": 16}
    assert len(described["preprocess"][0]["state"]["mean"]) == 2
    assert described["types"]["x"]["normalization"] == "centred"
    assert load_file(str(tmp_path / "out" / "model.safetensors"))


def test_a_stopped_run_resumes(tmp_path: Path) -> None:
    data = write_points(tmp_path / "points.txt")
    seen: list[int] = []
    hooks = RunHooks(
        report=lambda p, m, x: seen.append(x["epoch"]) if "epoch" in x else None,
        control=lambda: "stopped" if seen and seen[-1] >= 2 else None,
    )
    first = train_assembled(_assembly(), _params(data, tmp_path / "a"), hooks)
    assert first["stopped_early"]
    second = train_assembled(_assembly(), _params(data, tmp_path / "b", resume_from=str(tmp_path / "a")))
    assert second["epochs"] == 8 and not second["stopped_early"]


def test_components_that_do_not_fit_are_refused_with_the_value(tmp_path: Path) -> None:
    data = write_points(tmp_path / "points.txt")
    with pytest.raises(ProgramError, match="x: the normalization"):  # the model needs centred points
        train_assembled(_assembly(preprocess=[]), _params(data, tmp_path / "out"))


def test_unknown_components_and_options_are_named() -> None:
    with pytest.raises(ComponentError, match="no loss component 'points'"):
        components.build("points", "loss")
    with pytest.raises(ComponentError, match="depth"):
        components.build("two_layers", "model", {"depth": 3})


def test_a_training_step_says_which_components_and_settings() -> None:
    from backend.core.features.stages.training import assembly_of

    config = TrainingConfig(
        data_source="points",
        model_component="two_layers",
        preprocess_components=["centre"],
        component_options="two_layers.width=32",
    )
    chosen = assembly_of(config)
    assert chosen.model == Choice("two_layers", {"width": 32}) and chosen.loss.name == "cross_entropy"
    with pytest.raises(ValueError, match=r"component\.option"):
        assembly_of(config.model_copy(update={"component_options": "width=32"}))
    with pytest.raises(ValueError, match="Choose a source"):
        assembly_of(TrainingConfig())


def test_the_step_offers_components_only_when_a_source_and_a_model_are_there() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    def fields() -> dict[str, Any]:
        training = next(s for s in stage_catalog() if s["id"] == "training")
        return {f["key"]: f for f in training["fields"]}

    offered = fields()
    assert "components" in [o["value"] for o in offered["model_type"]["options"]]
    assert [o["value"] for o in offered["data_source"]["options"]] == ["points"]
    COMPONENTS.unregister("points")
    try:
        assert "components" not in [o["value"] for o in fields()["model_type"]["options"]]
    finally:
        COMPONENTS.register("points", ComponentSpec("points", "source", "Points", f"{Points.__module__}:Points"))


def test_a_plugin_registers_and_removes_components_and_value_types() -> None:
    from backend.core.engines.ml.runtime.values import KINDS
    from backend.core.features.plugins.context import PluginContext, PluginError

    context = PluginContext("demo", ["pipeline_component"])
    context.register_pipeline_component(ComponentSpec("demo_loss", "loss", "Demo", "demo:Loss"))
    context.register_value_type("demo_shape", lambda values, kind: (list(values), None))
    assert "demo_loss" in COMPONENTS and "demo_shape" in KINDS
    with pytest.raises(PluginError):
        context.register_value_type("demo_shape", lambda values, kind: (list(values), None))
    for undo in reversed(context._undo):
        undo()
    assert "demo_loss" not in COMPONENTS and "demo_shape" not in KINDS
    with pytest.raises(PluginError, match="does not declare"):
        PluginContext("demo", []).register_pipeline_component(ComponentSpec("d", "loss", "D", "demo:Loss"))


def test_evaluation_scores_as_the_validation_of_training_did(tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.assembled_model import evaluate_assembled
    from backend.core.engines.ml.runtime.manifest import describe

    data = write_points(tmp_path / "points.txt")
    trained = train_assembled(_assembly(), _params(data, tmp_path / "out"))
    assert describe(tmp_path / "out").kind == "assembled"
    held = (tmp_path / "points.txt").read_text(encoding="utf-8").split("\n")[:20]  # the validation quarter
    (tmp_path / "held.txt").write_text("\n".join(held), encoding="utf-8")
    result = evaluate_assembled(str(tmp_path / "out"), str(tmp_path / "held.txt"), device="cpu")
    assert result["metrics"]["loss"] == pytest.approx(trained["metrics"]["final_loss"], abs=1e-5)
    assert result["metrics"]["accuracy"] == pytest.approx(trained["metrics"]["final_accuracy"], abs=1e-5)
    assert result["metrics"]["evaluated_samples"] == 20


def test_the_evaluation_step_evaluates_an_assembled_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from backend.core.features.stages import evaluation
    from backend.core.pipeline.engine.job_builder import build_job
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    data = write_points(tmp_path / "points.txt")
    train_assembled(_assembly(), _params(data, tmp_path / "out"))
    job = build_job("evaluation", {"criteria": "accuracy >= 0.5"})
    job.config.model_path, job.config.dataset_path = str(tmp_path / "out"), data
    result = asyncio.run(evaluation.EvaluationHandler().execute(job))  # type: ignore[arg-type]
    assert result["criteria_passed"] and "accuracy" in result["summary"]


def test_a_model_cannot_make_a_component_read_outside_the_allowed_folders(tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.assembled_model import evaluate_assembled

    data = write_points(tmp_path / "points.txt")
    train_assembled(_assembly(), _params(data, tmp_path / "out", num_epochs=1))
    described = json.loads((tmp_path / "out" / "pipeline.json").read_text(encoding="utf-8"))
    described["source"]["options"] = {"extra_path": "/etc/hostname"}
    (tmp_path / "out" / "pipeline.json").write_text(json.dumps(described), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the folders"):
        evaluate_assembled(str(tmp_path / "out"), data, may_read=lambda path: False)
