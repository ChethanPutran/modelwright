"""The route of a model assembled from components (D29 §6).

    POST /predict     {"records": [{field: value}], "top_k"}; GET /info lists the fields

``components.json`` beside this file names the component classes, and ``code/`` holds their modules and the runtime.
Both are written by the deployer from its registry, never read from the model's folder.
"""

from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
if (ROOT / "code").is_dir():
    sys.path.insert(0, str(ROOT / "code"))  # the runtime and the modules of this model's components

try:
    import serving_app  # in a model image
except ImportError:
    from backend.core.engines.ml.runtime import serving_app

# From code/ in the image, which is why it cannot be an import statement above.
pipeline_runtime = import_module("backend.core.engines.ml.runtime.pipeline_runtime")


class PredictRequest(BaseModel):
    records: list[Any] = Field(description="objects keyed by field; GET /info lists the fields")
    top_k: int = Field(3, ge=1, le=20)


def _class(entry: str) -> Any:
    module, _, name = entry.partition(":")
    return getattr(import_module(module), name)


def create_app(model_dir: Path, metrics: Any) -> FastAPI:
    most_rows = int(os.environ.get("MAX_ROWS", "1024"))
    torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))
    used = json.loads((ROOT / "components.json").read_text(encoding="utf-8"))
    pipeline = pipeline_runtime.load(
        model_dir,
        [_class(e) for e in used["preprocess"]],
        _class(used["model"]),
        _class(used["decode"]) if used["decode"] else None,
        device=os.environ.get("DEVICE", "cpu"),
    )

    def model_info() -> dict[str, Any]:
        return {
            "model_format": "components",
            "components": {
                "model": pipeline.described["model"]["name"],
                "preprocess": [c["name"] for c in pipeline.described["preprocess"]],
            },
            "fields": [{"field": f, **pipeline.described["inputs"][f]} for f in pipeline.fields],
            "classes": list(pipeline.classes) or None,
            "parameters": pipeline.parameters(),
            "device": str(pipeline.device),
            "endpoints": ["/predict"],
        }

    app: FastAPI = serving_app.create_app("Modelwright component model server", metrics, model_info)

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        if not req.records or len(req.records) > most_rows:
            raise HTTPException(400, f"Send 1 to {most_rows} records in 'records'")
        try:
            answers = pipeline.predict(req.records, req.top_k)
        except ValueError as exc:  # a record a component cannot read
            raise HTTPException(400, str(exc)) from exc
        metrics.METRICS.count_classes(
            [a[0]["class"] for a in answers if isinstance(a, list) and a and isinstance(a[0], dict) and "class" in a[0]]
        )
        return {"predictions": answers}

    return app
