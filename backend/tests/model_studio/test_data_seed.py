"""The data seed (ISS-0580): runs with different seeds and one data seed are evaluated on the same held-out rows."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.modalities.data import recorded_split_seed, split_indices
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.engines.ml.training.programs import ProgramContext, ProgramParams
from backend.core.engines.model_studio.generative import _split
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

from .test_estimators import _node
from .test_estimators import _package as estimator_package
from .test_estimators import _regression_csv as estimator_table

ROWS = 60
SPLIT = 0.2


@pytest.fixture
def table(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(ROWS, 16)), columns=[f"f{i}" for i in range(16)])
    frame["price"] = frame["f0"] * 3 + 1
    path = tmp_path / "rows.csv"
    frame.to_csv(path, index=False)
    return path


def _train(table: Path, out: Path, package: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    if package is None:
        template = get_template("mlp_regressor")
        assert template is not None
        package = copy.deepcopy(template["package"])
    return train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(table),
            output_dir=str(out),
            num_epochs=1,
            validation_split=SPLIT,
            device="cpu",
            **kw,
        )
    )


def _means(out: Path) -> list[float]:
    """Feature means come from the training rows, so equal means tell that the same rows were held out."""
    means: list[float] = json.loads((out / "spec.json").read_text())["mean"]
    return means


def _weights(out: Path) -> torch.Tensor:
    return torch.cat([w.flatten() for w in load_file(str(out / "weights.safetensors")).values()])


def test_two_seeds_with_one_data_seed_hold_out_the_same_rows(table: Path, tmp_path: Path) -> None:
    first = _train(table, tmp_path / "a", seed=1, data_seed=7)
    second = _train(table, tmp_path / "b", seed=2, data_seed=7)
    assert (first["seed"], first["data_seed"], second["seed"], second["data_seed"]) == (1, 7, 2, 7)
    assert _means(tmp_path / "a") == _means(tmp_path / "b")
    assert not torch.equal(_weights(tmp_path / "a"), _weights(tmp_path / "b"))


def test_without_a_data_seed_the_split_follows_the_seed_as_before(table: Path, tmp_path: Path) -> None:
    result = _train(table, tmp_path / "a", seed=3)
    assert result["data_seed"] == 3
    _, train_rows = split_indices(ROWS, SPLIT, 3)
    expected = pd.read_csv(table)["f0"].iloc[train_rows].mean()
    assert _means(tmp_path / "a")[0] == pytest.approx(expected, abs=1e-5)


def test_evaluation_scores_the_rows_the_data_seed_held_out(table: Path, tmp_path: Path) -> None:
    result = _train(table, tmp_path / "a", seed=1, data_seed=7)
    report = evaluate_graph_model(str(tmp_path / "a"), str(table))
    assert report["split"] == "validation"
    assert report["metrics"]["rmse"] == pytest.approx(result["metrics"]["val_rmse"], rel=1e-3)


def test_a_model_from_before_the_data_seed_is_split_with_its_seed() -> None:
    assert recorded_split_seed({"seed": 5}) == 5
    assert recorded_split_seed({"seed": 5, "data_seed": 0}) == 0


def test_programs_split_with_the_data_seed() -> None:
    x = np.arange(40, dtype=np.float32).reshape(-1, 1)

    def held_out(**kw: Any) -> list[float]:
        params = ProgramParams("vae", "", "", validation_split=SPLIT, **kw)
        _, val = _split(x, ProgramContext(params, torch.device("cpu"), RunHooks(), None))
        return [float(row[0]) for row in val]

    assert held_out(seed=1, data_seed=9) == held_out(seed=2, data_seed=9)
    assert held_out(seed=1) != held_out(seed=2)


def test_a_scikit_learn_graph_splits_with_the_data_seed(tmp_path: Path) -> None:
    data = estimator_table(tmp_path / "r.csv")
    package = estimator_package([_node("model", "linear.Ridge@1")]).model_dump(mode="json")
    runs = [_train(data, tmp_path / str(seed), package, seed=seed, data_seed=7) for seed in (1, 2)]
    assert runs[0]["metrics"] == runs[1]["metrics"]  # ridge has no randomness, so only the split could differ
    assert _train(data, tmp_path / "other", package, seed=1)["metrics"] != runs[0]["metrics"]


def test_an_emptied_form_field_means_no_data_seed() -> None:
    assert TrainingConfig.model_validate({"data_seed": ""}).data_seed is None
    assert TrainingConfig.model_validate({"data_seed": 0}).data_seed == 0
