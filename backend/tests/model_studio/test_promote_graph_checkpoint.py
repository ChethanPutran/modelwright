"""Promoting a Model Studio graph checkpoint: exported as a servable graph model with its own weights (ISS-0137)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.training.options import OptimExtras
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import CHECKPOINT_FILE, GraphTrainingParams, train_graph
from backend.core.features.checkpoints.promote import (
    CheckpointPromoteError,
    checkpoint_weights,
    export_graph_checkpoint,
)
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.run_insights import scan_checkpoints


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A finished graph step's folder with best-k copies and its kept resume point."""
    root = tmp_path_factory.mktemp("graph")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["price"] = x[:, 0] * 2.0 - x[:, 1]
    frame.to_csv(root / "d.csv", index=False)
    template = get_template("mlp_regressor")
    assert template is not None
    params = GraphTrainingParams(
        package=copy.deepcopy(template["package"]),
        dataset_path=str(root / "d.csv"),
        output_dir=str(root / "out"),
        batch_size=32,
        num_epochs=4,
        early_stopping_patience=0,
        keep_epoch_checkpoints=True,
        keep_checkpoint=True,
    )
    train_graph(params)
    return root / "out"


def test_a_checkpoint_becomes_a_graph_model_with_its_own_weights(trained: Path, tmp_path: Path) -> None:
    source = trained / "checkpoints" / "checkpoint-10" / CHECKPOINT_FILE
    out = export_graph_checkpoint(source, trained, tmp_path / "v", {"id": "ck_10", "metrics": {"val_loss": 0.5}})
    assert graph_runtime.is_graph_model(out)
    assert not (out / CHECKPOINT_FILE).exists() and not (out / "checkpoints").exists()
    weights = load_file(str(out / graph_runtime.WEIGHTS_FILE))
    at_epoch_2 = torch.load(source, weights_only=True)["model"]
    final = load_file(str(trained / graph_runtime.WEIGHTS_FILE))
    assert all(torch.equal(weights[k], at_epoch_2[k]) for k in at_epoch_2)
    assert any(not torch.equal(weights[k], final[k]) for k in final)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["metrics"] == {"val_loss": 0.5}
    assert metrics["promoted_from"] == {"checkpoint": "ck_10", "epoch": 2, "step": 10, "weights": "training"}
    assert metrics["seed"] == 42  # the split stays, so evaluation still scores the held-out rows
    model = graph_runtime.load(out)
    assert model is not None


def test_an_unfinished_step_or_another_graph_revision_is_refused(trained: Path, tmp_path: Path) -> None:
    source = trained / "checkpoints" / "checkpoint-10" / CHECKPOINT_FILE
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(CheckpointPromoteError, match="did not finish"):
        export_graph_checkpoint(source, bare, tmp_path / "v1", {"id": "ck_10"})
    other = tmp_path / "other"
    shutil.copytree(trained, other)
    metrics = json.loads((other / "metrics.json").read_text())
    (other / "metrics.json").write_text(json.dumps({**metrics, "graph_revision": "something else"}))
    with pytest.raises(CheckpointPromoteError, match="different revision"):
        export_graph_checkpoint(source, other, tmp_path / "v2", {"id": "ck_10"})
    assert not (tmp_path / "v2").exists()


def test_graph_checkpoints_of_a_finished_step_are_offered_for_promotion(trained: Path) -> None:
    series: list[dict[str, Any]] = [{"step": 5 * n, "epoch": n, "val_loss": 1.0 / n} for n in (1, 2, 3, 4)]
    listed = scan_checkpoints({"outputs": {"output_path": str(trained)}, METRIC_SERIES_KEY: series})
    assert {c["id"]: c["promotable"] for c in listed} == {
        "ck_graph": True,
        "ck_5": True,
        "ck_10": True,
        "ck_15": True,
        "ck_20": True,
    }


def test_a_run_with_a_weight_average_is_promoted_with_the_average(tmp_path: Path) -> None:
    """The trainer serves the EMA weights, so a promoted checkpoint of such a run does too (ISS-0512)."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["price"] = x[:, 0] * 2.0 - x[:, 1]
    frame.to_csv(tmp_path / "d.csv", index=False)
    template = get_template("mlp_regressor")
    assert template is not None
    out = tmp_path / "out"
    train_graph(
        GraphTrainingParams(
            package=copy.deepcopy(template["package"]),
            dataset_path=str(tmp_path / "d.csv"),
            output_dir=str(out),
            batch_size=32,
            num_epochs=3,
            early_stopping_patience=0,
            keep_epoch_checkpoints=True,
            extras=OptimExtras(ema_decay=0.9),
        )
    )
    source = out / "checkpoints" / "checkpoint-10" / CHECKPOINT_FILE
    state = torch.load(source, weights_only=True)
    exported = export_graph_checkpoint(source, out, tmp_path / "v", {"id": "ck_10"})
    weights = load_file(str(exported / graph_runtime.WEIGHTS_FILE))
    shadow = state["ema"]["shadow"]
    assert all(torch.equal(weights[k], shadow[k]) for k in shadow)
    assert any(not torch.equal(shadow[k], state["model"][k]) for k in shadow)
    assert json.loads((exported / "metrics.json").read_text())["promoted_from"]["weights"] == "ema"


def test_the_average_is_matched_by_key_or_left_out() -> None:
    w = {"fc.weight": torch.zeros(2), "fc.bias": torch.zeros(1)}
    wrapped = {"module.fc.weight": torch.ones(2), "module.fc.bias": torch.ones(1)}
    weights, kind = checkpoint_weights({"model": w, "ema": {"shadow": wrapped}})
    assert kind == "ema" and torch.equal(weights["fc.weight"], torch.ones(2))
    assert checkpoint_weights({"model": w, "ema": {"shadow": {"other": torch.ones(1)}}})[1] == "training"
    assert checkpoint_weights({"model": w, "ema": None})[1] == "training"
