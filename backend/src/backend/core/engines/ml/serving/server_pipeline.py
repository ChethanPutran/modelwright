"""Server and Dockerfile templates for models assembled from components (D29 §6).

    POST /predict     {"records": [{field: value}], "top_k"}; GET /info lists the fields

Source text of files copied into the image by `pipeline_context.py`; this module is never imported by the server.
"""

PIPELINE_SERVER_PY = r"""
import json, os, sys, time
from importlib import import_module
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))  # the runtime and the modules of this model's components

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import server_metrics
from backend.core.engines.ml.runtime import pipeline_runtime

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "1024"))
torch.set_num_threads(int(os.environ.get("NUM_THREADS", "2")))


def _class(entry):
    module, _, name = entry.partition(":")
    return getattr(import_module(module), name)


# Written by the deployer from its registry, not read from the model's folder.
USED = json.loads((ROOT / "components.json").read_text(encoding="utf-8"))
PIPELINE = pipeline_runtime.load(
    MODEL_DIR,
    [_class(e) for e in USED["preprocess"]],
    _class(USED["model"]),
    _class(USED["decode"]) if USED["decode"] else None,
    device=os.environ.get("DEVICE", "cpu"),
)
STARTED = time.time()
app = FastAPI(title="Modelwright component model server")
server_metrics.install(app)


class PredictRequest(BaseModel):
    records: list[Any] = Field(description="objects keyed by field; GET /info lists the fields")
    top_k: int = Field(3, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - STARTED, 1)}


@app.get("/info")
def model_info():
    return {
        "model_format": "components",
        "components": {"model": PIPELINE.described["model"]["name"],
                       "preprocess": [c["name"] for c in PIPELINE.described["preprocess"]]},
        "fields": [{"field": f, **PIPELINE.described["inputs"][f]} for f in PIPELINE.fields],
        "classes": list(PIPELINE.classes) or None,
        "parameters": PIPELINE.parameters(),
        "device": str(PIPELINE.device),
        "endpoints": ["/predict"],
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.records or len(req.records) > MAX_ROWS:
        raise HTTPException(400, f"Send 1 to {MAX_ROWS} records in 'records'")
    try:
        answers = PIPELINE.predict(req.records, req.top_k)
    except ValueError as exc:  # a record a component cannot read
        raise HTTPException(400, str(exc)) from exc
    server_metrics.METRICS.count_classes(
        [a[0]["class"] for a in answers if isinstance(a, list) and a and isinstance(a[0], dict) and "class" in a[0]]
    )
    return {"predictions": answers}
"""

PIPELINE_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch=={torch}{torch_index} \\
 && pip install numpy safetensors fastapi==0.* "uvicorn[standard]"==0.*{extra_packages}
WORKDIR /app
COPY server.py server_metrics.py components.json /app/
COPY code /app/code
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""
