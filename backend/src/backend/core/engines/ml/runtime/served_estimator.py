"""The route of a Model Studio estimator graph (scikit-learn, no torch).

    POST /predict     {"inputs": [rows]}      rows are objects keyed by feature name, or lists in feature order

The image holds ``estimator_runtime.py`` (loads ``model.skops`` after the hash and type checks of that file) and
``graph_runtime.py`` (its error type), and installs the scikit-learn and skops versions of the training host.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    import estimator_runtime  # in a model image
    import graph_runtime
    import input_stats
    import serving_app
except ImportError:
    from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime, input_stats, serving_app


class PredictRequest(BaseModel):
    inputs: list[Any] = Field(default_factory=list, description="table rows: objects keyed by feature, or lists")
    top_k: int = Field(3, ge=1, le=20)


def create_app(model_dir: Path, metrics: Any) -> FastAPI:
    most_rows = int(os.environ.get("MAX_ROWS", "1024"))
    em = estimator_runtime.load(model_dir)
    trained = graph_runtime.training_metrics(model_dir)
    recorder = input_stats.Recorder.load(model_dir)

    def model_info() -> dict[str, Any]:
        return {
            "model_format": estimator_runtime.FORMAT,
            "task": em.task,
            "input": em.kind,
            "features": em.spec.get("features") or None,
            "classes": em.classes or None,
            "estimator": em.spec.get("final_estimator"),
            "parameters": em.parameters(),
            "optimization": em.info or None,
            "metrics": trained.get("metrics"),
            "endpoints": ["/predict"],
        }

    app: FastAPI = serving_app.create_app("Modelwright estimator model server", metrics, model_info, recorder)

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        try:
            if not req.inputs or len(req.inputs) > most_rows:
                raise HTTPException(400, f"Send 1 to {most_rows} rows in 'inputs'")
            x = em.tabular_array(req.inputs)
            preds = em.predictions(em.forward(x), req.top_k)
            if recorder is not None:
                recorder.observe(input_stats.tabular_features(x, em.spec.get("features") or []), x)
        except graph_runtime.GraphInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        metrics.METRICS.count_classes([p["label"] for p in preds if isinstance(p, dict) and "label" in p])
        return {"predictions": preds}

    return app
