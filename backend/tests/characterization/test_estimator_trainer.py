"""The scikit-learn trainer: a forest fitted in chunks with cross-validation, and a stop between chunks. It has no
resume. Predictions of the saved model stand in for its weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

from .golden import Recorder, check, files

CHAIN = ["$in:x", "scale:x", "scale:out", "forest:x", "forest:pred", "$out:y"]
PACKAGE: dict[str, Any] = {
    "name": "characterized_forest",
    "symbols": {"B": {"example": 8}},
    "submodels": {"model": {"definition": "Model"}},
    "definitions": {
        "Model": {
            "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 4]}}],
            "outputs": [{"name": "y"}],
            "nodes": [
                {"id": "scale", "uid": "scale", "op": "estimator.prep.StandardScaler", "params": {}},
                {
                    "id": "forest",
                    "uid": "forest",
                    "op": "estimator.ensemble.RandomForestClassifier",
                    "params": {"n_estimators": 20},
                },
            ],
            "edges": [{"src": a, "dst": b} for a, b in zip(CHAIN[::2], CHAIN[1::2], strict=True)],
        }
    },
}


def _run(tmp_path: Path, stop_at_trees: int = 0) -> dict[str, Any]:
    data = tmp_path / "data.csv"
    x = np.random.default_rng(0).normal(size=(120, 4)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(4)])
    frame["label"] = np.where(x[:, 0] + x[:, 1] > 0, "yes", "no")
    frame.to_csv(data, index=False)
    out = tmp_path / "out"
    params = GraphTrainingParams(package=PACKAGE, dataset_path=str(data), output_dir=str(out), cv_folds=3)
    recorder = Recorder()
    if stop_at_trees:  # the forest reports its progress in the message only
        seen: list[str] = []
        report = recorder.hooks.report
        recorder.hooks.report = lambda p, m, x: (seen.append(m), report(p, m, x))[1]
        recorder.hooks.control = lambda: "stopped" if f"n_estimators {stop_at_trees}/20" in seen else None
    result = train_graph(params, recorder.hooks)
    loaded = graph_runtime.load(out)
    predicted = (
        loaded.model.predict_proba(x[:8]) if hasattr(loaded.model, "predict_proba") else loaded.model.predict(x[:8])
    )
    return {
        "result": result,
        "reported": recorder.metrics,
        "files": files(out),
        "predicted": np.asarray(predicted).tolist(),
    }


def test_a_complete_run(tmp_path: Path) -> None:
    check("estimator_full", _run(tmp_path), tmp_path)


def test_stop_keeps_the_trees_fitted_so_far(tmp_path: Path) -> None:
    check("estimator_stopped", _run(tmp_path, stop_at_trees=6), tmp_path)
