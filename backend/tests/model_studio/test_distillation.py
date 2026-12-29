"""Knowledge distillation in graph training: a small model learns from a trained one, or from an average of itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file

from backend.core.engines.ml.modalities.data import DataSpec
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.model_studio.distillation import Distiller, DistillSettings
from backend.core.engines.model_studio.trainer import GraphTrainingError, GraphTrainingParams, train_graph

FEATURES = 6
CLASSES = ("far", "near")


def _mlp(width: int) -> dict[str, Any]:
    def node(name: str, op: str, **params: Any) -> dict[str, Any]:
        return {"id": name, "op": op, "params": params}

    chain = ["$in:x", "wide:x", "wide:out", "act:x", "act:out", "head:x", "head:out", "$out:logits"]
    graph = {
        "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", FEATURES]}}],
        "outputs": [{"name": "logits"}],
        "nodes": [
            node("wide", "core.nn.Linear@1", in_features=FEATURES, out_features=width),
            node("act", "core.act.ReLU@1"),
            node("head", "core.nn.Linear@1", in_features=width, out_features=len(CLASSES)),
        ],
        "edges": [{"src": a, "dst": b} for a, b in zip(chain[::2], chain[1::2], strict=True)],
    }
    return {
        "name": f"mlp{width}",
        "symbols": {"B": {"example": 4}},
        "submodels": {"model": {"definition": "Main"}},
        "definitions": {"Main": graph},
    }


def _rows(path: Path, wrong: float = 0.0, scale: float = 1.0) -> str:
    """Points inside or outside a circle; ``wrong`` of the labels are swapped, and ``scale`` stretches the features."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, FEATURES))
    near = (x[:, 0] ** 2 + x[:, 1] ** 2) < 1.4
    near ^= rng.random(len(x)) < wrong
    frame = pd.DataFrame(x * scale, columns=[f"f{i}" for i in range(FEATURES)])
    frame["label"] = np.where(near, "near", "far")
    frame.to_csv(path, index=False)
    return str(path)


def _train(
    tmp_path: Path, name: str, data: str, width: int, hooks: RunHooks | None = None, **extra: Any
) -> dict[str, Any]:
    settings: dict[str, Any] = {"batch_size": 32, "num_epochs": 25, "learning_rate": 5e-3, "early_stopping_patience": 0}
    params = GraphTrainingParams(
        package=_mlp(width), dataset_path=data, output_dir=str(tmp_path / name), device="cpu", **(settings | extra)
    )
    return train_graph(params, hooks)


@pytest.fixture(scope="module")
def teacher(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("teacher")
    result = _train(folder, "teacher", _rows(folder / "clean.csv"), 64, num_epochs=40)
    assert result["metrics"]["val_accuracy"] > 0.9
    return str(result["model_path"])


def _accuracy(model_dir: str, path: str) -> float:
    gm = graph_runtime.load(model_dir)
    frame = pd.read_csv(path)
    answers = [p["label"] for p in gm.predict_rows(frame[[f"f{i}" for i in range(FEATURES)]].to_dict("records"))]
    return float(np.mean([a == b for a, b in zip(answers, frame["label"], strict=True)]))


def test_a_student_learns_from_the_teacher_what_bad_labels_hide(tmp_path: Path, teacher: str) -> None:
    truth, noisy = _rows(tmp_path / "truth.csv"), _rows(tmp_path / "noisy.csv", wrong=0.4)
    before = load_file(str(Path(teacher) / "weights.safetensors"))
    distill = DistillSettings("logits", teacher, alpha=0.95)
    student = _train(tmp_path, "student", noisy, 12, distill=distill)
    alone = _train(tmp_path, "alone", noisy, 12)
    assert _accuracy(student["model_path"], truth) > 0.9 > _accuracy(alone["model_path"], truth) + 0.1
    assert "val_distill_loss" in student["metrics"] and "val_distill_loss" not in alone["metrics"]
    assert student["distillation"]["compression"] > 4 and student["distillation"]["teacher_path"] == teacher
    assert alone["distillation"] is None
    after = load_file(str(Path(teacher) / "weights.safetensors"))
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_the_loss_is_the_softened_divergence_scaled_back(teacher: str) -> None:
    gm = graph_runtime.load(teacher)
    spec = DataSpec(
        "tabular", "classification", "x", "logits", classes=list(CLASSES), mean=gm.spec["mean"], std=gm.spec["std"]
    )
    x, answers = torch.randn(5, FEATURES), torch.randn(5, 2)
    distiller = Distiller(DistillSettings("logits", teacher, 0.3, 4.0), gm.model, spec, torch.device("cpu"))
    task = torch.tensor(2.0)
    p = (gm.model(x) / 4).softmax(-1)
    divergence = (p * (p.log() - (answers / 4).log_softmax(-1))).sum(-1).mean()
    expected = 0.7 * task + 0.3 * 16 * divergence
    assert torch.allclose(distiller.loss(x, answers, task), expected, atol=1e-5)


def test_the_teacher_sees_inputs_as_in_its_own_training(tmp_path: Path, teacher: str) -> None:
    gm = graph_runtime.load(teacher)
    raw = np.random.default_rng(1).normal(size=(8, FEATURES)).astype(np.float32)
    mean, std = np.arange(FEATURES, dtype=np.float32), np.full(FEATURES, 3.0, dtype=np.float32)
    spec = DataSpec("tabular", "classification", "x", "logits", list(CLASSES), mean=mean.tolist(), std=std.tolist())
    distiller = Distiller(DistillSettings("logits", teacher), gm.model, spec, torch.device("cpu"))
    seen = distiller._teacher(torch.from_numpy((raw - mean) / std))
    theirs = (raw - np.array(gm.spec["mean"], np.float32)) / np.array(gm.spec["std"], np.float32)
    assert torch.allclose(seen, gm.forward(theirs), atol=1e-4)


def test_features_of_another_width_go_through_a_layer_that_is_not_saved(tmp_path: Path, teacher: str) -> None:
    noisy = _rows(tmp_path / "noisy.csv", wrong=0.4)
    settings = DistillSettings("features", teacher, alpha=0.8, features="wide:wide")
    result = _train(tmp_path, "student", noisy, 12, distill=settings, num_epochs=3)
    weights = load_file(str(Path(result["model_path"]) / "weights.safetensors"))
    assert {k.split(".")[-2] for k in weights} == {"wide", "head"}
    assert graph_runtime.load(result["model_path"]).parameters() == result["parameters"]["total"]
    assert result["distillation"]["features"] == "wide:wide"


@pytest.mark.parametrize("kind", ["self", "features"])
def test_a_stopped_distillation_resumes_where_it_was(tmp_path: Path, teacher: str, kind: str) -> None:
    data = _rows(tmp_path / "d.csv")
    settings = DistillSettings(kind, "" if kind == "self" else teacher, features="wide:wide", decay=0.9)
    calls = {"n": 0}

    def control() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] > 20 else None  # 15 batches per epoch

    whole = _train(tmp_path, "whole", data, 12, distill=settings, num_epochs=4)
    stopped = _train(tmp_path, "part", data, 12, RunHooks(control=control), distill=settings, num_epochs=4)
    assert stopped["stopped_early"]
    state = torch.load(tmp_path / "part" / "checkpoint.pt", weights_only=True)["distill"]
    assert bool(state.get("teacher")) == (kind == "self") and bool(state["aids"]) == (kind == "features")
    resumed = _train(tmp_path, "rest", data, 12, distill=settings, num_epochs=4, resume_from=str(tmp_path / "part"))
    assert resumed["steps"] == whole["steps"] and not resumed["stopped_early"]
    assert resumed["distillation"]["kind"] == kind


def test_the_averaged_teacher_follows_the_student() -> None:
    student = torch.nn.Linear(2, 2, bias=False)
    spec = DataSpec("tabular", "regression", "x", "y")
    distiller = Distiller(DistillSettings("self", decay=0.75), student, spec, torch.device("cpu"))
    start = student.weight.detach().clone()
    with torch.no_grad():
        student.weight.add_(4.0)
    assert torch.equal(distiller.teacher.weight, start)
    distiller.after_step(student)
    assert torch.allclose(distiller.teacher.weight, start + 1.0)


def test_what_cannot_be_distilled_is_explained(tmp_path: Path, teacher: str) -> None:
    data = _rows(tmp_path / "d.csv")
    renamed = pd.read_csv(data).replace({"label": {"near": "close"}})
    renamed.to_csv(tmp_path / "renamed.csv", index=False)
    for settings, path, message in (
        (DistillSettings("logits"), data, "needs a teacher"),
        (DistillSettings("logits", str(tmp_path)), data, "cannot be loaded"),
        (DistillSettings("logits", teacher), str(tmp_path / "renamed.csv"), "must match"),
        (DistillSettings("features", teacher, features="wide"), data, "student_node:teacher_node"),
        (DistillSettings("features", teacher, features="wide:nowhere"), data, "teacher graph has no layer node"),
        (DistillSettings("self", temperature=0), data, "temperature above 0"),
    ):
        with pytest.raises(GraphTrainingError, match=message):
            _train(tmp_path, "bad", path, 12, distill=settings, num_epochs=1)
