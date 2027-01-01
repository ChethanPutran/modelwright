"""The Model Studio graph trainer: a table with EMA and accumulation, a distilled run, and a folder of images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file

from backend.core.engines.ml.training.options import OptimExtras
from backend.core.engines.model_studio.distillation import DistillSettings
from backend.core.engines.model_studio.trainer import CHECKPOINT_FILE, GraphTrainingParams, train_graph

from .golden import Recorder, check, check_weights, files, old_checkpoint


def _node(name: str, op: str, **params: Any) -> dict[str, Any]:
    return {"id": name, "op": op, "params": params}


def _package(inputs: list[Any], nodes: list[dict[str, Any]], classes: int) -> dict[str, Any]:
    """A chain of nodes from one input ``x`` to one output ``logits``."""
    ids = [n["id"] for n in nodes]
    sources = ["$in:x", *[f"{i}:out" for i in ids]]
    targets = [*[f"{i}:x" for i in ids], "$out:logits"]
    graph = {
        "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", *inputs]}}],
        "outputs": [{"name": "logits"}],
        "nodes": nodes,
        "edges": [{"src": a, "dst": b} for a, b in zip(sources, targets, strict=True)],
    }
    return {
        "name": f"characterized{classes}",
        "symbols": {"B": {"example": 4}},
        "submodels": {"model": {"definition": "Main"}},
        "definitions": {"Main": graph},
    }


def _table_package(width: int = 12) -> dict[str, Any]:
    return _package(
        [6],
        [
            _node("wide", "core.nn.Linear@1", in_features=6, out_features=width),
            _node("act", "core.act.ReLU@1"),
            _node("drop", "core.nn.Dropout@1", p=0.1),
            _node("head", "core.nn.Linear@1", in_features=width, out_features=2),
        ],
        2,
    )


def _table(path: Path) -> Path:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6))
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(6)])
    frame["label"] = np.where(x[:, 0] + x[:, 1] > 0, "up", "down")
    frame.to_csv(path, index=False)
    return path


def _images(root: Path) -> Path:
    rng = np.random.default_rng(0)
    for label, base in (("dark", 40), ("light", 200)):
        (root / label).mkdir(parents=True)
        for i in range(20):
            pixels = np.clip(base + rng.integers(-30, 30, size=(8, 8, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(root / label / f"{i}.png")
    return root


def _run(params: GraphTrainingParams, stop_after_epoch: int = 0) -> dict[str, Any]:
    recorder = Recorder((lambda m: m.get("epoch") == stop_after_epoch) if stop_after_epoch else None)
    result = train_graph(params, recorder.hooks)
    out = Path(params.output_dir)
    return {"result": result, "reported": recorder.metrics, "files": files(out), "checkpoints": recorder.checkpoints}


def _params(tmp_path: Path, name: str, data: Path, **extra: Any) -> GraphTrainingParams:
    settings: dict[str, Any] = {
        "package": _table_package(),
        "batch_size": 16,
        "num_epochs": 4,
        "learning_rate": 1e-2,
        "gradient_accumulation_steps": 2,
        "keep_epoch_checkpoints": True,
        "device": "cpu",
        "extras": OptimExtras(ema_decay=0.9),
    }
    return GraphTrainingParams(dataset_path=str(data), output_dir=str(tmp_path / name), **(settings | extra))


def _weights(folder: Path) -> dict[str, torch.Tensor]:
    return load_file(str(folder / "weights.safetensors"))


def test_a_complete_run(tmp_path: Path) -> None:
    data = _table(tmp_path / "data.csv")
    check("graph_full", _run(_params(tmp_path, "out", data)), tmp_path)
    check_weights("graph_full", _weights(tmp_path / "out"))


def test_early_stopping_on_a_target(tmp_path: Path) -> None:
    data = _table(tmp_path / "data.csv")
    params = _params(
        tmp_path, "out", data, num_epochs=20, target_metric="val_accuracy", target_op=">=", target_value=0.8
    )
    check("graph_target", _run(params), tmp_path)


def test_stop_then_resume(tmp_path: Path) -> None:
    data = _table(tmp_path / "data.csv")
    check("graph_stopped", _run(_params(tmp_path, "first", data), stop_after_epoch=2), tmp_path)
    saved = torch.load(tmp_path / "first" / CHECKPOINT_FILE, weights_only=True)
    check("graph_checkpoint", {"keys": sorted(saved), "epoch": saved["epoch"], "step": saved["step"]}, tmp_path)
    check("graph_resumed", _run(_params(tmp_path, "second", data, resume_from=str(tmp_path / "first"))), tmp_path)
    check_weights("graph_resumed", _weights(tmp_path / "second"))


def test_a_checkpoint_of_the_old_code_resumes(tmp_path: Path) -> None:
    data = _table(tmp_path / "data.csv")
    _run(_params(tmp_path, "first", data), stop_after_epoch=2)
    old = old_checkpoint("graph_old_checkpoint", tmp_path / "first" / CHECKPOINT_FILE, tmp_path / "old")
    check("graph_resumed_old", _run(_params(tmp_path, "out", data, resume_from=str(old))), tmp_path)
    check_weights("graph_resumed_old", _weights(tmp_path / "out"))


def test_a_distilled_run(tmp_path: Path) -> None:
    data = _table(tmp_path / "data.csv")
    _run(_params(tmp_path, "teacher", data, package=_table_package(24)))
    distill = DistillSettings(kind="logits", teacher_path=str(tmp_path / "teacher"))
    check("graph_distilled", _run(_params(tmp_path, "student", data, distill=distill)), tmp_path)
    check_weights("graph_distilled", _weights(tmp_path / "student"))


def test_a_folder_of_images(tmp_path: Path) -> None:
    package = _package(
        [3, 8, 8],
        [
            _node("flat", "core.tensor.Flatten@1"),
            _node("head", "core.nn.Linear@1", in_features=192, out_features=2),
        ],
        2,
    )
    data = _images(tmp_path / "images")
    check("graph_images", _run(_params(tmp_path, "out", data, package=package, num_epochs=2)), tmp_path)
    check_weights("graph_images", _weights(tmp_path / "out"))
