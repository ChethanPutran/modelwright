"""Server and Dockerfile templates for Model Studio estimator graphs (scikit-learn, no torch).

    POST /predict     {"inputs": [rows]}      rows are objects keyed by feature name, or lists in feature order

Source text of files copied into the image by `deploy.build_context`; this module is never imported by the server.
The image holds ``estimator_runtime.py`` (loads ``model.skops`` after the hash and type checks of that file) and
``graph_runtime.py`` (its error type), and installs the scikit-learn and skops versions of the training host.
"""

ESTIMATOR_SERVER_PY = r"""
import os, time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import estimator_runtime
import graph_runtime
import input_stats
import server_metrics

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "1024"))

em = estimator_runtime.load(MODEL_DIR)
TRAINED = graph_runtime.training_metrics(MODEL_DIR)
STARTED = time.time()
app = FastAPI(title="Modelwright estimator model server")
server_metrics.install(app)  # request counters, GET /metrics and the rollout traffic split
INPUTS = input_stats.Recorder.load(MODEL_DIR)
if INPUTS is not None:
    server_metrics.METRICS.add_section(INPUTS.snapshot)

# Optional API key: set API_KEY in the container to require it on every route but /health.
_API_KEY = os.environ.get("API_KEY", "")


@app.middleware("http")
async def require_api_key(request, call_next):
    if _API_KEY and request.url.path != "/health":
        import hmac

        given = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(given.encode(), _API_KEY.encode()):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Missing or wrong API key"}, status_code=401)
    return await call_next(request)


class PredictRequest(BaseModel):
    inputs: list[Any] = Field(default_factory=list, description="table rows: objects keyed by feature, or lists")
    top_k: int = Field(3, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - STARTED, 1)}


@app.get("/info")
def model_info():
    return {
        "model_format": estimator_runtime.FORMAT,
        "task": em.task,
        "input": em.kind,
        "features": em.spec.get("features") or None,
        "classes": em.classes or None,
        "estimator": em.spec.get("final_estimator"),
        "parameters": em.parameters(),
        "optimization": em.info or None,
        "metrics": TRAINED.get("metrics"),
        "endpoints": ["/predict"],
    }


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        if not req.inputs or len(req.inputs) > MAX_ROWS:
            raise HTTPException(400, f"Send 1 to {MAX_ROWS} rows in 'inputs'")
        x = em.tabular_array(req.inputs)
        preds = em.predictions(em.forward(x), req.top_k)
        if INPUTS is not None:
            INPUTS.observe(input_stats.tabular_features(x, em.spec.get("features") or []), x)
    except graph_runtime.GraphInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    server_metrics.METRICS.count_classes([p["label"] for p in preds if isinstance(p, dict) and "label" in p])
    return {"predictions": preds}
"""

ESTIMATOR_DOCKERFILE = """FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install numpy=={numpy} scikit-learn=={sklearn} skops=={skops} fastapi==0.* "uvicorn[standard]"==0.*{extra_packages}
WORKDIR /app
COPY estimator_runtime.py graph_runtime.py input_stats.py server.py server_metrics.py /app/
COPY model /app/model
RUN useradd --create-home --uid 10001 model
USER model
EXPOSE {port}
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "{port}"]
"""
