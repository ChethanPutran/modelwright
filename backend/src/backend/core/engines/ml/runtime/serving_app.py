"""The web app every model server is (D29 §6): health, model details, request metrics and the serving policy. The
module of a model's format (``served_*.py``, ``served.py`` in the image) adds the routes that run the model.

Copied into every model server image; imports nothing from the platform.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI


def create_app(title: str, metrics: Any, info: Callable[[], dict[str, Any]], inputs: Any = None) -> FastAPI:
    """``metrics`` is the image's ``server_metrics`` module: request counters, ``GET /metrics``, the rollout traffic
    split, API keys and rate limits (D26 §5). ``inputs`` records statistics of what is asked, for drift."""
    app = FastAPI(title=title)
    metrics.install(app)
    if inputs is not None:
        metrics.METRICS.add_section(inputs.snapshot)
    started = time.time()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "uptime_seconds": round(time.time() - started, 1)}

    @app.get("/info")
    def model_info() -> dict[str, Any]:
        return info()

    return app
