"""The Ray execution backend with an injected fake client (no ray, no cluster)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from backend.core.pipeline.compute import ray_backend, service
from backend.core.pipeline.compute.ray_backend import RayNodeDispatcher, cluster_machines, task_resources
from backend.core.pipeline.engine.orchestration.pipeline_bridge import RemoteNodeError
from backend.core.platform.config import settings


class FakeRay:
    def __init__(self, fail: bool = False) -> None:
        self.submitted: list[tuple[dict[str, Any], dict[str, float]]] = []
        self.cancelled: list[Any] = []
        self.fail = fail
        self.shut = False

    def submit(self, payload: dict[str, Any], resources: dict[str, float]) -> str:
        self.submitted.append((payload, resources))
        return "ref-1"

    def get(self, handle: Any) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("worker died")
        return {"result": {"model": "/m"}, "job": None}

    def cancel(self, handle: Any) -> None:
        self.cancelled.append(handle)

    def nodes(self) -> list[dict[str, Any]]:
        return [
            {
                "NodeManagerHostname": "ray-1",
                "Alive": True,
                "Resources": {"CPU": 8.0, "GPU": 2.0, "memory": 32 * 1024**3},
            }
        ]

    def shutdown(self) -> None:
        self.shut = True


def _job() -> Any:
    from backend.core.pipeline.engine.executor import NodeJobProxy

    return NodeJobProxy("j", "e", "p", "n", config={"resources": {"cpu": 4, "gpu": 1, "memory_gb": 16}})


def test_dispatch_submits_a_task_with_the_steps_resources_and_returns_its_result() -> None:
    client = FakeRay()
    dispatcher = RayNodeDispatcher(client=client)
    assert asyncio.run(dispatcher.dispatch("model_training", _job())) == {"model": "/m"}
    payload, resources = client.submitted[0]
    assert payload["node_type"] == "model_training"
    assert resources == {"num_cpus": 4.0, "num_gpus": 1.0, "memory": 16 * 1024**3}


def test_a_failed_ray_task_becomes_a_remote_node_error() -> None:
    dispatcher = RayNodeDispatcher(client=FakeRay(fail=True))
    with pytest.raises(RemoteNodeError, match="worker died"):
        asyncio.run(dispatcher.dispatch("model_training", _job()))


def test_default_resources_and_cluster_nodes_as_machines() -> None:
    assert task_resources("x", SimpleNamespace(config={}, metadata={})) == {"num_cpus": 1.0, "num_gpus": 0.0}
    machine = cluster_machines(FakeRay())[0]
    assert machine["id"] == "ray-1" and machine["status"] == "online"
    assert machine["hardware"]["cpu_count"] == 8 and len(machine["hardware"]["gpus"]) == 2


def test_backend_is_listed_unavailable_with_a_message_when_ray_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    monkeypatch.setattr(ray_backend, "availability", lambda: (False, "Install the ray package"))
    row = next(b for b in service.backends() if b["id"] == "ray")
    assert row["state"] == "unavailable" and "Install the ray package" in row["description"]
    monkeypatch.setattr(ray_backend, "availability", lambda: (True, ""))
    assert next(b for b in service.backends() if b["id"] == "ray")["state"] == "available"


def test_real_client_without_ray_raises_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ray_backend, "availability", lambda: (False, "Install the ray package"))
    with pytest.raises(ray_backend.RayUnavailableError, match="Install the ray package"):
        ray_backend.RealRayClient("auto")
