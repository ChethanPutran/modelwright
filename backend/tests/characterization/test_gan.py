"""The GAN trainer (generative plugin): two optimizers, with and without accumulation and EMA. It has no resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from modelwright_generative.gan import GanTrainingParams, train_gan
from safetensors.torch import load_file

from backend.core.engines.ml.training.options import OptimExtras

from .golden import Recorder, check, check_weights, files


def _mlp(width: int, out: int) -> dict[str, Any]:
    chain = ["$in:x", "wide:x", "wide:out", "act:x", "act:out", "head:x", "head:out", "$out:y"]
    return {
        "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", width]}}],
        "outputs": [{"name": "y"}],
        "nodes": [
            {"id": "wide", "op": "core.nn.Linear@1", "params": {"in_features": width, "out_features": 16}},
            {"id": "act", "op": "core.act.ReLU@1", "params": {}},
            {"id": "head", "op": "core.nn.Linear@1", "params": {"in_features": 16, "out_features": out}},
        ],
        "edges": [{"src": a, "dst": b} for a, b in zip(chain[::2], chain[1::2], strict=True)],
    }


PACKAGE: dict[str, Any] = {
    "name": "characterized_gan",
    "symbols": {"B": {"example": 8}},
    "submodels": {"model": {"definition": "Generator"}, "discriminator": {"definition": "Critic"}},
    "definitions": {"Generator": _mlp(4, 2), "Critic": _mlp(2, 1)},
}


def _run(tmp_path: Path, stop_after_epoch: int = 0, **extra: Any) -> dict[str, Any]:
    data = tmp_path / "real.csv"
    values = np.random.default_rng(0).normal(loc=[3.0, -2.0], scale=[0.5, 2.0], size=(128, 2))
    pd.DataFrame(values, columns=["a", "b"]).to_csv(data, index=False)
    settings: dict[str, Any] = {"learning_rate": 2e-3, "num_epochs": 3, "batch_size": 16, "device": "cpu"}
    out = tmp_path / "out"
    params = GanTrainingParams(package=PACKAGE, dataset_path=str(data), output_dir=str(out), **(settings | extra))
    # The GAN reports the epoch's number only as its step count (8 steps an epoch).
    recorder = Recorder((lambda m: m.get("step") == 8 * stop_after_epoch) if stop_after_epoch else None)
    result = train_gan(params, recorder.hooks)
    return {"result": result, "reported": recorder.metrics, "files": files(out)}


def _check_weights(name: str, out: Path) -> None:
    check_weights(f"{name}_generator", load_file(str(out / "weights.safetensors")))
    check_weights(f"{name}_discriminator", load_file(str(out / "discriminator.safetensors")))


def test_a_complete_run(tmp_path: Path) -> None:
    check("gan_full", _run(tmp_path, discriminator_steps=2), tmp_path)
    _check_weights("gan_full", tmp_path / "out")


def test_accumulation_and_a_weight_average(tmp_path: Path) -> None:
    record = _run(tmp_path, gradient_accumulation_steps=2, num_epochs=6, extras=OptimExtras(ema_decay=0.9))
    check("gan_accumulated", record, tmp_path)
    _check_weights("gan_accumulated", tmp_path / "out")


def test_stop_keeps_the_generator(tmp_path: Path) -> None:
    check("gan_stopped", _run(tmp_path, stop_after_epoch=1), tmp_path)
    _check_weights("gan_stopped", tmp_path / "out")
