"""The web app every model server is (D29 §6): health, model details, request metrics and the serving policy. The
module of a model's format (``served_*.py``, ``served.py`` in the image) adds the routes that run the model.

Copied into every model server image; imports nothing from the platform.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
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
        named = getattr(app.state, "components", None)
        return {"components": named, **info()} if named else info()

    return app


def name_components(app: FastAPI, model_dir: Path) -> None:
    """Have ``/info`` name the components in the model's ``pipeline.json`` (D31 §3). Called by ``server.py``."""
    try:
        saved = json.loads((model_dir / "pipeline.json").read_text(encoding="utf-8"))
        app.state.components = {
            "preprocess": [part["name"] for part in saved.get("preprocess") or []],
            "model": saved["model"]["name"],
            "decode": (saved.get("decode") or {}).get("name") or None,
        }
    except (OSError, ValueError, KeyError, TypeError):  # a plugin's layout, which records none
        app.state.components = None
