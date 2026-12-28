"""GAN training recipe (gan.py): a generator graph learns a 2-D Gaussian against a discriminator graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from modelwright_generative.gan import GanTrainingParams, train_gan

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.model_studio.trainer import GraphTrainingError


def _mlp(inp: str, width: int, hidden: int, out: int, out_name: str) -> dict[str, Any]:
    return {
        "inputs": [{"name": inp, "type": {"dtype": "float32", "shape": ["B", width]}}],
        "outputs": [{"name": out_name}],
        "nodes": [
            {"id": "fc1", "op": "core.nn.Linear@1", "params": {"in_features": width, "out_features": hidden}},
            {"id": "act", "op": "core.act.ReLU@1", "params": {}},
            {"id": "fc2", "op": "core.nn.Linear@1", "params": {"in_features": hidden, "out_features": out}},
        ],
        "edges": [
            {"src": f"$in:{inp}", "dst": "fc1:x"},
            {"src": "fc1:out", "dst": "act:x"},
            {"src": "act:out", "dst": "fc2:x"},
            {"src": "fc2:out", "dst": f"$out:{out_name}"},
        ],
    }


def _gan_package(features: int = 2, discriminator: bool = True) -> dict[str, Any]:
    package: dict[str, Any] = {
        "name": "toy_gan",
        "symbols": {"B": {"example": 8}},
        "submodels": {"model": {"definition": "Generator"}},
        "definitions": {"Generator": _mlp("z", 4, 32, features, "sample")},
    }
    if discriminator:
        package["definitions"]["Critic"] = _mlp("x", features, 32, 1, "logit")
        package["submodels"]["discriminator"] = {"definition": "Critic"}
    return package


def _gaussian_csv(path: Path, rows: int = 1024) -> Path:
    rng = np.random.default_rng(0)
    data = rng.normal(loc=[3.0, -2.0], scale=[0.5, 2.0], size=(rows, 2))
    pd.DataFrame(data, columns=["a", "b"]).to_csv(path, index=False)
    return path


def test_the_generator_learns_the_data_distribution(tmp_path: Path) -> None:
    reports: list[dict[str, Any]] = []
    result = train_gan(
        GanTrainingParams(
            package=_gan_package(),
            dataset_path=str(_gaussian_csv(tmp_path / "real.csv")),
            output_dir=str(tmp_path / "out"),
            learning_rate=2e-3,
            num_epochs=40,
        ),
        RunHooks(report=lambda p, m, x: reports.append(x)),
    )
    assert result["task"] == "gan" and result["epochs"] == 40
    history = result["history"]
    assert result["metrics"]["moment_gap"] < 0.35, result["metrics"]  # standardised data: an untrained G is ~1
    assert {"d_loss", "g_loss", "d_real", "d_fake"} <= set(history[-1])
    assert any("d_loss" in r for r in reports)

    # The saved generator loads like any graph model and turns noise into samples of the data's shape.
    gm = graph_runtime.load(tmp_path / "out")
    assert gm.spec["kind"] == "gan_tabular" and gm.spec["noise_dim"] == 4 and gm.spec["features"] == ["a", "b"]
    with torch.no_grad():
        samples = gm.model(torch.randn(256, 4)).numpy() * np.array(gm.spec["std"]) + np.array(gm.spec["mean"])
    assert samples.shape == (256, 2)
    assert abs(samples[:, 0].mean() - 3.0) < 0.6 and abs(samples[:, 1].mean() + 2.0) < 1.0
    assert (tmp_path / "out" / "discriminator.safetensors").exists()


def test_stop_ends_training_and_keeps_the_generator(tmp_path: Path) -> None:
    calls = {"n": 0}

    def control() -> str:
        calls["n"] += 1
        return "stopped" if calls["n"] > 5 else "running"

    result = train_gan(
        GanTrainingParams(
            package=_gan_package(),
            dataset_path=str(_gaussian_csv(tmp_path / "real.csv")),
            output_dir=str(tmp_path / "out"),
            num_epochs=50,
        ),
        RunHooks(control=control),
    )
    assert result["stopped_early"] and result["steps"] == 5
    assert (tmp_path / "out" / "weights.safetensors").exists()


@pytest.mark.parametrize(
    ("package", "message"),
    [
        (_gan_package(discriminator=False), "discriminator"),
        (_gan_package(features=3), "numeric columns"),
    ],
)
def test_mismatched_graphs_are_refused(tmp_path: Path, package: dict[str, Any], message: str) -> None:
    with pytest.raises(GraphTrainingError, match=message):
        train_gan(
            GanTrainingParams(
                package=package, dataset_path=str(_gaussian_csv(tmp_path / "real.csv")), output_dir=str(tmp_path / "o")
            )
        )
