"""What this server can train (``GET /model-studio/capabilities``), read from the registries and the settings, so a
client such as Doc Explainer can ask instead of assuming."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from backend.core.engines.ml.tasks import TASKS
from backend.core.engines.ml.training.programs import PROGRAMS
from backend.core.engines.model_studio.components import catalog
from backend.core.engines.model_studio.config import MGIR_VERSION
from backend.core.engines.model_studio.custom_components import CustomCodeDisabledError
from backend.core.engines.model_studio.custom_lowering import check_graph_execution
from backend.core.platform.config import settings
from backend.core.platform.environment import package_version
from backend.core.tenancy.identity.auth import auth_enabled


def _programs() -> list[dict[str, Any]]:
    specs = [(name, PROGRAMS.get(name)) for name in PROGRAMS]
    return [{"id": n, "label": s.label, "summary": s.summary, "available": s.available} for n, s in specs]


def _tasks() -> list[dict[str, Any]]:
    tasks = [TASKS.get(name) for name in TASKS]
    return [
        {"id": t.name, "label": t.label, "metrics": list(t.metrics), "modalities": list(t.modalities)} for t in tasks
    ]


def _components() -> dict[str, Any]:
    found = catalog()
    text = json.dumps(found, sort_keys=True, default=str)
    return {"hash": f"sha256:{hashlib.sha256(text.encode()).hexdigest()}", "count": len(found["components"])}


def _custom_code() -> dict[str, Any]:
    reason = None
    try:
        check_graph_execution(
            settings.CUSTOM_CODE_EXECUTION, settings.CUSTOM_CODE_ISOLATION, auth_enabled(), in_process=True
        )
    except CustomCodeDisabledError as exc:
        reason = str(exc)
    return {"training": reason is None, "isolation": settings.CUSTOM_CODE_ISOLATION, "reason": reason}


def _devices() -> list[dict[str, Any]]:
    import psutil
    import torch

    devices: list[dict[str, Any]] = [{"kind": "cpu", "name": "CPU", "memory_bytes": int(psutil.virtual_memory().total)}]
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            found = torch.cuda.get_device_properties(index)
            devices.append({"kind": "cuda", "name": found.name, "memory_bytes": int(found.total_memory)})
    return devices


def studio_capabilities() -> dict[str, Any]:
    """The ``StudioCapabilities`` contract."""
    return {
        "version": package_version("backend") or "unknown",
        "mgir_version": MGIR_VERSION,
        "programs": _programs(),
        "tasks": _tasks(),
        "components": _components(),
        "custom_code": _custom_code(),
        "devices": _devices(),
    }
