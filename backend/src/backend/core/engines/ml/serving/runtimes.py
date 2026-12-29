"""Model servers that plugins add beside the built-in one (D26 §6, D27 §5, kind ``serving_runtime``).

The built-in runtime (``docker``: the platform's FastAPI servers) is always there and is not listed here. A plugin's
runtime, such as vLLM of ``plugins/modelwright-serving-pro``, is chosen with the Deployment step's ``serving_framework``.
Its image is built and run like every model server's, on this machine or on Kubernetes, so it must answer ``/health`` and
``/info`` on the platform's port and install ``server_metrics`` (keys, limits, metrics).

The process that builds the image needs the plugin: with a deploy runner, that is the runner.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.platform.backends import load_plugins
from backend.core.platform.first_party import install_hint, provider

BUILT_IN = ("docker", "fastapi", "container", "custom", "")  # names of the built-in runtime
KIND = "serving_runtime"


@dataclass(frozen=True)
class ServingRuntime:
    """``check(model_path)`` says why a model cannot be served ("" when it can). ``server`` is the source of the image's
    ``server.py``; ``dockerfile`` its Dockerfile, with ``{port}`` for the server's port. ``options`` names the
    ``DeploymentConfig`` settings the server reads as JSON from ``RUNTIME_OPTIONS``; ``fields`` are their stage-catalog
    fields, shown when the runtime is chosen."""

    id: str
    label: str
    check: Callable[[Path], str]
    server: str
    dockerfile: str
    options: tuple[str, ...] = ()
    fields: tuple[dict[str, Any], ...] = ()
    needs_gpu: bool = False
    start_seconds: int = 180  # how long loading a model may take before the server answers /health
    min_memory_gb: float = 0  # the smallest memory limit a container can start with
    shm_size: str | None = None  # shared memory of the container, for a server with several processes


SERVING_RUNTIMES: dict[str, ServingRuntime] = {}


class RuntimeSettingsError(ValueError):
    """A deployment's settings do not fit its runtime; ``field`` is the setting to change."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        super().__init__(message)


class UnknownRuntimeError(RuntimeSettingsError):
    """The step names a runtime that no built-in code and no enabled plugin provides; the message says what to do."""

    def __init__(self, message: str) -> None:
        super().__init__("serving_framework", message)


def register_runtime(runtime: ServingRuntime) -> Callable[[], None]:
    """Add a plugin's runtime; returns the undo."""
    if runtime.id in BUILT_IN or runtime.id in SERVING_RUNTIMES:
        raise ValueError(f"serving runtime {runtime.id!r} is already registered")
    SERVING_RUNTIMES[runtime.id] = runtime

    def undo() -> None:
        SERVING_RUNTIMES.pop(runtime.id, None)

    return undo


def serving_runtime(name: str) -> ServingRuntime | None:
    """The runtime a step names, None for the built-in one; loads the enabled plugins when this process has not."""
    key = (name or "").lower()
    if key in BUILT_IN:
        return None
    if key not in SERVING_RUNTIMES:
        load_plugins()
    if key in SERVING_RUNTIMES:
        return SERVING_RUNTIMES[key]
    plugin = provider(KIND, key)
    if plugin is not None:
        raise UnknownRuntimeError(f"Serving with {plugin.provides[KIND][key]} is not available: {install_hint(plugin)}")
    raise UnknownRuntimeError(
        f"Serving framework {name!r} is not available; use 'docker' (FastAPI model server container)"
    )


def runtime_arguments(config: DeploymentConfig) -> dict[str, Any]:
    """What the deployer needs to serve with a plugin's runtime ({} for the built-in servers); RuntimeSettingsError when the
    settings do not fit it. Checked before a run starts (``job_builder``) and again by the step."""
    runtime = serving_runtime(config.serving_framework)
    if runtime is None:
        return {}
    if (config.deployment_target or "local").lower() not in ("local", "docker", "kubernetes"):
        raise RuntimeSettingsError(
            "deployment_target", f"{runtime.label} runs on this machine or on Kubernetes; choose one of them"
        )
    if runtime.needs_gpu and not config.gpu:
        raise RuntimeSettingsError("gpu", f"{runtime.label} needs a GPU: turn on 'Use GPUs'")
    if _gigabytes(config.memory_limit) < runtime.min_memory_gb:
        raise RuntimeSettingsError(
            "memory_limit",
            f"{runtime.label} needs a memory limit of at least {runtime.min_memory_gb:g}g, and more for a large model; "
            f"it is {config.memory_limit}",
        )
    options = {name: getattr(config, name) for name in runtime.options}
    return {"runtime": runtime.id, "runtime_options": {**options, "gpu_count": config.gpu_count}}


def _gigabytes(limit: str) -> float:
    """Docker's memory notation (``512m``, ``8g``, bytes) in GB; one that is not understood passes, Docker refuses it."""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)([kmg]?)b?", limit.strip().lower())
    return float(found[1]) * {"": 1, "k": 2**10, "m": 2**20, "g": 2**30}[found[2]] / 2**30 if found else float("inf")
