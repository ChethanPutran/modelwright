"""Forecasting: sMAPE and MASE, multi-step windows, multi-column regression and a TCN graph trained on windows."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from first_party_plugins import registered, use

from backend.core.engines.ml.modalities.data import DataError, load_dataset
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.modalities.tabular.data import is_window_table
from backend.core.engines.ml.tasks import get_task
from backend.core.engines.ml.tasks.metrics import forecasting_metrics, mase, naive_scale, regression_metrics, smape

use("modelwright-timeseries")
from modelwright_timeseries.modality import featurize
from modelwright_timeseries.windows import make_windows


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-timeseries"):
        yield


def _series(path: Path, rows: int = 240) -> Path:
    t = np.arange(rows)
    pd.DataFrame({"load": np.sin(t / 4.0) + 0.01 * t}).to_csv(path, index=False)
    return path


def _tcn_forecaster(window: int, steps: int) -> dict[str, Any]:
    """Window [B, W] -> [B, 1, W] -> two TCN blocks (dilation 1, 2) -> last step -> Linear to the next ``steps``."""
    nodes = [
        ("seq", "core.tensor.reshape@1", {"shape": [1, -1]}),
        ("tcn1", "pack.temporal.TCNBlock@1", {"in_channels": 1, "out_channels": 8, "dilation": 1}),
        ("tcn2", "pack.temporal.TCNBlock@1", {"in_channels": 8, "out_channels": 8, "dilation": 2}),
        ("last", "core.tensor.select@1", {"dim": -1, "index": -1}),
        ("head", "core.nn.Linear@1", {"in_features": 8, "out_features": steps}),
    ]
    edges = [{"src": "$in:x", "dst": "seq:x"}]
    edges += [{"src": f"{a}:out", "dst": f"{b}:x"} for (a, _, _), (b, _, _) in pairwise(nodes)]
    edges.append({"src": "head:out", "dst": "$out:y"})
    return {
        "name": "tcn_forecaster",
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 8}},
        "submodels": {"model": {"definition": "Model"}},
        "definitions": {
            "Model": {
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", window]}}],
                "outputs": [{"name": "y"}],
                "nodes": [{"id": i, "uid": i, "op": op, "params": p} for i, op, p in nodes],
                "edges": edges,
            }
        },
    }


# ---- metrics ------------------------------------------------------------------------------------------------------


def test_smape_follows_its_formula_and_counts_zero_over_zero_as_perfect() -> None:
    pred, actual = torch.tensor([110.0, 0.0, 50.0]), torch.tensor([100.0, 0.0, 100.0])
    expected = 100 / 3 * (2 * 10 / 210 + 0 + 2 * 50 / 150)
    assert smape(pred, actual) == pytest.approx(expected)
    assert smape(torch.tensor([1.0]), torch.tensor([-1.0])) == pytest.approx(200.0)  # the upper bound


def test_mase_divides_the_mae_by_the_naive_one_step_error() -> None:
    series = [1.0, 3.0, 2.0, 6.0]
    assert naive_scale(series) == pytest.approx((2 + 1 + 4) / 3)
    assert naive_scale(series, lag=2) == pytest.approx((1 + 3) / 2)
    assert naive_scale([5.0]) == 0.0
    pred, actual = torch.tensor([2.0, 4.0]), torch.tensor([1.0, 1.0])
    assert mase(pred, actual, scale=2.0) == pytest.approx(1.0)  # MAE 2 over scale 2
    assert mase(pred, actual, scale=0.0) is None  # constant series: undefined, left out


def test_forecasting_metrics_extend_regression_metrics_for_one_or_several_steps() -> None:
    actual = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    pred = torch.tensor([[1.5, 2.0], [3.0, 3.0]])
    metrics = forecasting_metrics(pred, actual, scale=1.0)
    assert metrics["mae"] == pytest.approx(0.375) and metrics["mase"] == pytest.approx(0.375)
    assert {"mse", "rmse", "r2", "smape"} <= metrics.keys()
    assert "mase" not in forecasting_metrics(pred, actual, scale=0.0)
    single = forecasting_metrics(torch.tensor([[1.0], [2.0]]), torch.tensor([1.0, 3.0]), scale=1.0)
    assert single["mae"] == regression_metrics(torch.tensor([[1.0], [2.0]]), torch.tensor([1.0, 3.0]))["mae"] == 0.5
    assert {"smape", "mase"} <= set(get_task("forecasting").metrics)


# ---- multi-step windows -------------------------------------------------------------------------------------------


def test_multi_step_windows_write_one_target_column_per_step(tmp_path: Path) -> None:
    result = make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "w", window_size=4, horizon=2, horizon_steps=3)
    frame = pd.read_csv(result["output_path"])
    assert list(frame.columns)[-3:] == ["target__h1", "target__h2", "target__h3"]
    assert "target" not in frame.columns and is_window_table(list(frame.columns)[:-3])
    assert len(frame) == 240 - 4 - (2 + 3 - 1) + 1
    series = np.sin(np.arange(240) / 4.0) + 0.01 * np.arange(240)
    # The window covers steps 0..3; h1 is 2 steps after its end (step 5), then 6 and 7.
    np.testing.assert_allclose(frame.iloc[0, -3:].to_numpy(), series[5:8], atol=1e-5)
    assert result["stats"]["horizon_steps"] == 3


def test_one_step_is_the_default_and_keeps_the_single_target_column(tmp_path: Path) -> None:
    result = featurize(str(_series(tmp_path / "s.csv")), tmp_path / "w", FeaturizeConfig(window_size=4))
    assert pd.read_csv(result["output_path"]).columns[-1] == "target"
    assert result["summary"].endswith("predicting 1 ahead")
    several = featurize(
        str(_series(tmp_path / "s.csv")), tmp_path / "w3", FeaturizeConfig(window_size=4, horizon_steps=3)
    )
    assert several["summary"].endswith("predicting 3 steps from 1 ahead")


def test_short_series_names_the_steps_it_needs(tmp_path: Path) -> None:
    short = tmp_path / "short.csv"
    pd.DataFrame({"x": np.arange(8.0)}).to_csv(short, index=False)
    with pytest.raises(DataError, match="over 4 steps need at least"):
        make_windows(str(short), tmp_path / "o", window_size=3, horizon_steps=4)


def test_step_columns_load_as_a_multi_column_regression_target(tmp_path: Path) -> None:
    out = make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "w", window_size=6, horizon_steps=3)
    x, y, spec = load_dataset(Path(out["output_path"]), "", "auto", [None, 6])
    assert x.shape[1] == 6 and y.shape == (len(x), 3)
    assert spec.task == "regression" and spec.targets == ["target__h1", "target__h2", "target__h3"]
    assert spec.target == "target__h1" and "target__h1" not in spec.features
    _, y2, spec2 = load_dataset(Path(out["output_path"]), "target__h1,target__h3", "regression", [None, 7])
    assert y2.shape == (len(x), 2) and spec2.targets == ["target__h1", "target__h3"]
    with pytest.raises(DataError, match="need regression"):
        load_dataset(Path(out["output_path"]), "", "classification", [None, 6])


def test_featurize_catalog_offers_steps_to_predict_for_time_series_only() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    stage = next(s for s in stage_catalog() if s["id"] == "featurize")
    field = next(f for f in stage["fields"] if f["key"] == "horizon_steps")
    assert field["default"] == 1 and field["showWhen"] == {"modality": ["timeseries"]}


# ---- training and evaluating a forecaster -------------------------------------------------------------------------


def test_tcn_graph_trains_on_multi_step_windows_and_evaluates_with_mase_and_smape(tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
    from backend.core.engines.ml.runtime import graph_runtime
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    windows = make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "w", window_size=12, horizon_steps=3)
    result = train_graph(
        GraphTrainingParams(
            package=_tcn_forecaster(12, 3),
            dataset_path=windows["output_path"],
            output_dir=str(tmp_path / "model"),
            num_epochs=4,
            learning_rate=5e-3,
        )
    )
    assert result["task"] == "regression" and np.isfinite(result["metrics"]["val_loss"])
    report = evaluate_graph_model(result["model_path"], windows["output_path"])
    assert report["learning_task"] == "forecasting" and report["split"] == "validation"
    metrics = report["metrics"]
    assert 0 <= metrics["smape"] <= 200 and metrics["mase"] > 0
    frame = pd.read_csv(windows["output_path"])
    assert report["mase_scale"] == pytest.approx(naive_scale(frame["target__h1"].to_numpy()), rel=1e-4)
    assert len(report["samples"][0]["target"]) == 3 and len(report["samples"][0]["values"]) == 3
    assert "sMAPE" in headline(report) and "MASE" in headline(report)
    model = graph_runtime.load(result["model_path"])
    assert len(model.predict_rows([[0.5] * 12])[0]["values"]) == 3


def test_a_single_output_graph_is_rejected_for_several_steps(tmp_path: Path) -> None:
    from backend.core.engines.model_studio.trainer import GraphTrainingError, GraphTrainingParams, train_graph

    windows = make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "w", window_size=12, horizon_steps=3)
    with pytest.raises(GraphTrainingError, match=r"3 target columns .* must be \[B, 3\]"):
        train_graph(
            GraphTrainingParams(
                package=_tcn_forecaster(12, 1), dataset_path=windows["output_path"], output_dir=str(tmp_path / "m")
            )
        )


def test_single_step_window_models_report_forecasting_metrics_and_plain_tables_do_not(tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.model_studio.templates import get_template
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    template = get_template("mlp_regressor")
    assert template is not None
    windows = make_windows(str(_series(tmp_path / "s.csv")), tmp_path / "w", window_size=16)
    trained = train_graph(
        GraphTrainingParams(
            package=copy.deepcopy(template["package"]),
            dataset_path=windows["output_path"],
            output_dir=str(tmp_path / "model"),
            num_epochs=2,
        )
    )
    report = evaluate_graph_model(trained["model_path"], windows["output_path"])
    assert report["learning_task"] == "forecasting" and {"smape", "mase"} <= report["metrics"].keys()
    assert isinstance(report["samples"][0]["target"], float)

    plain = pd.read_csv(windows["output_path"])
    plain.columns = [f"f{i}" for i in range(16)] + ["price"]
    plain.to_csv(tmp_path / "plain.csv", index=False)
    other = train_graph(
        GraphTrainingParams(
            package=copy.deepcopy(template["package"]),
            dataset_path=str(tmp_path / "plain.csv"),
            output_dir=str(tmp_path / "plain_model"),
            num_epochs=1,
        )
    )
    report = evaluate_graph_model(other["model_path"], str(tmp_path / "plain.csv"))
    assert report["learning_task"] == "regression" and "smape" not in report["metrics"]


# ---- the forecasting starter template ------------------------------------------------------------------------------


def _two_series(path: Path, rows: int = 240) -> Path:
    t = np.arange(rows)
    pd.DataFrame({"temp": np.cos(t / 6.0), "load": np.sin(t / 4.0) + 0.01 * t}).to_csv(path, index=False)
    return path


def test_tcn_template_is_sized_from_featurized_windows_trains_and_reports_mase_and_smape(tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.model_studio.instantiate import instantiate
    from backend.core.engines.model_studio.templates import ranked
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    assert [t.id for t in ranked("time_series", "forecasting")] == ["tcn_forecaster", "blank"]
    windows = make_windows(
        str(_two_series(tmp_path / "s.csv")), tmp_path / "w", target_column="load", window_size=12, horizon_steps=3
    )
    fitted = instantiate("tcn_forecaster", {"path": windows["output_path"], "kind": "table"}, "forecasting", None, None)
    assert fitted["diagnostics"] == []
    model = fitted["package"]["definitions"]["Model"]
    nodes = {n["id"]: n["params"] for n in model["nodes"]}
    assert nodes["seq"]["shape"] == [2, 12] and nodes["tcn1"]["in_channels"] == 2
    assert nodes["head"]["out_features"] == 3 and model["inputs"][0]["type"]["shape"] == ["B", 24]

    result = train_graph(
        GraphTrainingParams(
            package=fitted["package"],
            dataset_path=windows["output_path"],
            output_dir=str(tmp_path / "model"),
            num_epochs=3,
            learning_rate=5e-3,
        )
    )
    assert result["task"] == "regression" and np.isfinite(result["metrics"]["val_loss"])
    report = evaluate_graph_model(result["model_path"], windows["output_path"])
    assert report["learning_task"] == "forecasting"
    assert 0 <= report["metrics"]["smape"] <= 200 and report["metrics"]["mase"] > 0
    assert len(report["samples"][0]["values"]) == 3


def test_tcn_template_on_a_raw_series_keeps_its_sizes_and_says_to_featurize(tmp_path: Path) -> None:
    from backend.core.engines.model_studio.instantiate import instantiate

    fitted = instantiate(
        "tcn_forecaster", {"path": str(_series(tmp_path / "s.csv")), "kind": "time_series"}, "forecasting", None, None
    )
    assert [d["code"] for d in fitted["diagnostics"]] == ["W-FIT-002"]
    head = next(n for n in fitted["package"]["definitions"]["Model"]["nodes"] if n["id"] == "head")
    assert head["params"]["out_features"] == 1
