"""Execution and storage backends that plugins add (D27 §5, kinds ``execution_backend`` and ``storage_backend``).

The built-in ones stay where they are (``ORCHESTRATION_BACKEND`` local and shared_memory; ``ARTIFACT_STORE``
local, s3, gcs and azure). A plugin's backend is chosen with the same setting, by its id. Both registries live in the
platform layer, so the orchestrator, the artifact store and the settings screen can all read them.

A process that meets a backend id it does not know loads the enabled plugins first (``load_plugins``), by name, as the
engine loads the stage handlers: the platform layer imports nothing above it.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.core.platform.first_party import provider

logger = logging.getLogger(__name__)

PLUGIN_LOADER = "backend.core.features.plugins:ensure_plugins_loaded"
BUILT_IN_EXECUTION = ("local", "shared_memory")
BUILT_IN_STORAGE = ("local", "s3", "gcs", "azure")


@dataclass(frozen=True)
class ExecutionBackend:
    """``make()`` returns a node dispatcher: ``async start()``, ``async stop()`` and ``async dispatch(node_type, job)``
    that runs one step where the backend runs steps and returns its result (``RayNodeDispatcher`` of
    ``plugins/modelwright-distributed`` is one)."""

    id: str
    label: str
    description: str
    make: Callable[[], Any]
    # (usable, reason): whether it can run here, and what to install or set when not.
    availability: Callable[[], tuple[bool, str]] = lambda: (True, "")
    # The machines behind a started dispatcher, as rows of the Compute screen (``api/schemas/compute.py`` Machine).
    machines: Callable[[Any], list[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class StorageBackend:
    """``make(settings)`` returns an artifact store (``ArtifactStore``: put, open_local, ...)."""

    id: str
    label: str
    make: Callable[[Any], Any]


EXECUTION_BACKENDS: dict[str, ExecutionBackend] = {}
STORAGE_BACKENDS: dict[str, StorageBackend] = {}


class UnknownBackendError(LookupError):
    """A setting names a backend no built-in code and no enabled plugin provides."""


def load_plugins() -> None:
    """Load the enabled plugins in this process (a pipeline worker, a fresh child process) once."""
    module, _, attr = PLUGIN_LOADER.partition(":")
    getattr(importlib.import_module(module), attr)()


def execution_backend(backend_id: str) -> ExecutionBackend:
    if backend_id not in EXECUTION_BACKENDS:
        load_plugins()
    if backend_id not in EXECUTION_BACKENDS:
        plugin = provider("execution_backend", backend_id)
        if plugin is not None:
            raise UnknownBackendError(
                f"ORCHESTRATION_BACKEND={backend_id!r} needs the {plugin.label} plugin: install it "
                f"({plugin.install}), or choose another backend"
            )
        raise UnknownBackendError(
            f"ORCHESTRATION_BACKEND={backend_id!r} is not built in and no enabled plugin adds it; "
            f"use {', '.join(BUILT_IN_EXECUTION + tuple(EXECUTION_BACKENDS))}"
        )
    return EXECUTION_BACKENDS[backend_id]


def storage_backend(backend_id: str) -> StorageBackend:
    if backend_id not in STORAGE_BACKENDS:
        load_plugins()
    if backend_id not in STORAGE_BACKENDS:
        raise UnknownBackendError(
            f"ARTIFACT_STORE={backend_id!r} is not built in and no enabled plugin adds it; "
            f"use {', '.join(BUILT_IN_STORAGE + tuple(STORAGE_BACKENDS))}"
        )
    return STORAGE_BACKENDS[backend_id]
