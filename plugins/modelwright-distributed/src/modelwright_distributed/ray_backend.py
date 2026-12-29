"""Running pipeline steps on a Ray cluster (``ORCHESTRATION_BACKEND=ray``, d21 "Compute").

``RayNodeDispatcher`` has the interface the executor expects of a remote dispatcher (``dispatch(node_type, job)``, like
the shared-memory one): it serialises the job, submits it as a Ray task asking for the step's CPUs, GPUs and memory,
and applies the job state the task sends back. The task (``run_serialized_node``, in the core, so the cluster's machines
need the backend and not this plugin) rebuilds the job on the Ray worker and runs the same stage handler a shared-memory
worker runs. ``ray`` is imported only when the first client is created; ``RayClient`` is injectable and faked in tests. Without the package the backend is listed as unavailable
(``availability``) and starting it fails with the package to install.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from datetime import UTC, datetime
from typing import Any, Protocol

from backend.core.pipeline.engine.orchestration.pipeline_bridge import (
    RemoteNodeError,
    run_serialized_node,
    serialize_job,
    sync_job,
)
from backend.core.platform.backends import ExecutionBackend
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

GIB = 1024**3
RAY_PACKAGE = "ray"


class RayUnavailableError(RuntimeError):
    """The ray package is not installed."""


class RayClient(Protocol):
    """What the dispatcher needs of Ray; tests pass a fake."""

    def submit(self, payload: dict[str, Any], resources: dict[str, float]) -> Any: ...

    def get(self, handle: Any) -> dict[str, Any]: ...

    def cancel(self, handle: Any) -> None: ...

    def nodes(self) -> list[dict[str, Any]]: ...

    def shutdown(self) -> None: ...


def availability() -> tuple[bool, str]:
    """(usable, reason when not): ray must be installed."""
    if importlib.util.find_spec(RAY_PACKAGE) is None:
        return False, "Install the ray package (uv add ray) on the API host and the Ray workers to use this backend"
    return True, ""


class RealRayClient:
    """The real client (imports ray when created)."""

    def __init__(self, address: str) -> None:
        found, reason = availability()
        if not found:
            raise RayUnavailableError(reason)
        import ray

        self._ray = ray
        if not ray.is_initialized():
            ray.init(address=address or "auto", ignore_reinit_error=True, logging_level=logging.WARNING)
        self._remote = ray.remote(run_serialized_node)

    def submit(self, payload: dict[str, Any], resources: dict[str, float]) -> Any:
        return self._remote.options(**resources).remote(payload)

    def get(self, handle: Any) -> dict[str, Any]:
        result: dict[str, Any] = self._ray.get(handle)
        return result

    def cancel(self, handle: Any) -> None:
        self._ray.cancel(handle, force=True)

    def nodes(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = self._ray.nodes()
        return found

    def shutdown(self) -> None:
        self._ray.shutdown()


def task_resources(node_type: str, job: Any) -> dict[str, float]:
    """What the Ray task asks for: the step's CPUs and memory (``node_requirements`` units) and its ``gpu`` resource."""
    config = getattr(job, "config", None)
    declared = (config.get("resources") if isinstance(config, dict) else getattr(config, "resources", None)) or {}
    meta = getattr(job, "metadata", None) or {}
    declared = declared or (meta.get("node_config") or {}).get("resources") or {}
    resources = {"num_cpus": float(declared.get("cpu", 1)), "num_gpus": float(declared.get("gpu", 0))}
    memory = declared.get("memory_gb")
    if memory:
        resources["memory"] = float(memory) * GIB
    return resources


class RayNodeDispatcher:
    """Runs pipeline nodes as Ray tasks (see the module docstring)."""

    def __init__(self, client: RayClient | None = None, address: str | None = None) -> None:
        self._client = client
        self.address = address if address is not None else settings.COMPUTE_RAY_ADDRESS

    @property
    def client(self) -> RayClient:
        if self._client is None:
            raise RuntimeError("RayNodeDispatcher.start() has not been called")
        return self._client

    async def start(self) -> None:
        if self._client is None:
            self._client = await asyncio.to_thread(RealRayClient, self.address)
        logger.info("Ray node dispatcher started (address=%s)", self.address)

    async def stop(self) -> None:
        if self._client is not None:
            await asyncio.to_thread(self._client.shutdown)
            self._client = None

    async def dispatch(self, node_type: str, job: Any) -> Any:
        """Send one node to the cluster and wait for its result."""
        payload = {"node_type": node_type, "job": serialize_job(job)}
        handle = self.client.submit(payload, task_resources(node_type, job))
        try:
            output = await asyncio.to_thread(self.client.get, handle)
        except asyncio.CancelledError:
            await asyncio.shield(asyncio.to_thread(self.client.cancel, handle))
            raise
        except Exception as exc:  # boundary: Ray raises its own error types (task failed, worker died, cancelled)
            raise RemoteNodeError(f"{node_type} node failed on the Ray cluster: {exc}") from exc
        sync_job(job, output.get("job"))
        if "error" in output:
            raise RemoteNodeError(str(output["error"]))
        return output.get("result")


def cluster_machines(client: RayClient) -> list[dict[str, Any]]:
    """The Ray cluster's nodes as Compute-screen machines."""
    machines = []
    for node in client.nodes():
        resources = node.get("Resources") or {}
        name = str(node.get("NodeManagerHostname") or node.get("NodeID"))
        machines.append(
            {
                "id": name,
                "name": name,
                "status": "online" if node.get("Alive") else "lost",
                "last_heartbeat_at": datetime.now(UTC),
                "hardware": {
                    "cpu_count": int(resources.get("CPU", 0)) or None,
                    "memory_gb": round(float(resources.get("memory", 0)) / GIB, 1) or None,
                    "gpus": [{"name": "GPU", "memory_gb": 0.0}] * int(resources.get("GPU", 0)),
                },
                "usage": None,
                "worker_count": 1,
                "active_steps": 0,
            }
        )
    return machines


def dispatcher_machines(dispatcher: RayNodeDispatcher) -> list[dict[str, Any]]:
    """The machines of a started dispatcher's cluster."""
    return cluster_machines(dispatcher.client)


RAY = ExecutionBackend(
    id="ray",
    label="Ray cluster",
    description="Run steps on a Ray cluster.",
    make=RayNodeDispatcher,
    availability=lambda: availability(),  # looked up when called
    machines=dispatcher_machines,
)
