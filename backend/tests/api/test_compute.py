"""Compute screen (d21 "Compute"): executors, machines, utilisation history and the step queue, from real sources."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries

from backend.common.enums import NodeStatus
from backend.core.pipeline.compute import hardware, samples, service
from backend.core.pipeline.engine.control import controls, node_key
from backend.core.pipeline.engine.orchestration.models import WorkerHeartbeat
from backend.core.platform import backends
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.main import app

SNAPSHOT = {
    "hardware": {"cpu_count": 8, "memory_gb": 32.0, "gpus": []},
    "usage": {"cpu_percent": 12.0, "memory_percent": 40.0, "gpu_percent": None, "vram_percent": None},
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(samples.reset_sample_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    monkeypatch.setattr(service, "snapshot", lambda: SNAPSHOT)
    yield TestClient(app)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(samples.reset_sample_store())


def test_backends_mark_the_configured_executor_active(client: TestClient) -> None:
    with without_plugin_entries("execution_backend"):
        rows = {b["id"]: b for b in client.get("/api/v1/compute/backends").json()}
    assert "Distributed plugin" in rows["ray"]["description"]
    assert {i: b["state"] for i, b in rows.items()} == {
        "local": "active",
        "shared_memory": "available",
        "ray": "unavailable",
    }


def test_a_runtime_whose_plugin_is_missing_names_it(client: TestClient) -> None:
    with without_plugin_entries("compute_runtime"):
        rows = {r["id"]: r for r in client.get("/api/v1/compute/runtimes").json()}
    assert [i for i, r in rows.items() if r["available"]] == ["auto", "process", "docker"]
    assert "Distributed plugin" in rows["kubernetes"]["reason"]


def test_a_server_set_to_a_missing_plugins_backend_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends, "load_plugins", lambda: None)
    with (
        without_plugin_entries("execution_backend"),
        pytest.raises(backends.UnknownBackendError, match=r"Distributed plugin.*--extra plugin-distributed"),
    ):
        backends.execution_backend("ray")


def test_local_mode_lists_this_machine(client: TestClient) -> None:
    [machine] = client.get("/api/v1/compute/machines").json()
    assert machine["id"] == hardware.machine_id() and machine["status"] == "online"
    assert machine["hardware"]["cpu_count"] == 8 and machine["usage"]["cpu_percent"] == 12.0
    assert machine["worker_count"] == 1 and machine["active_steps"] == 0


def test_local_machine_cannot_be_renamed_or_removed_over_the_api(client: TestClient) -> None:
    machine_id = hardware.machine_id()
    assert client.get("/api/v1/compute/machines").json()[0]["editable"] is False
    assert client.patch(f"/api/v1/compute/machines/{machine_id}", json={"name": "x"}).status_code == 409
    assert client.delete(f"/api/v1/compute/machines/{machine_id}").status_code == 409


def test_the_real_snapshot_reads_this_machine() -> None:
    found = hardware.snapshot()
    assert found["hardware"]["cpu_count"] >= 1 and found["hardware"]["memory_gb"] > 0
    assert 0 <= found["usage"]["memory_percent"] <= 100


def test_shared_memory_machines_come_from_worker_heartbeats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    now = datetime.now(UTC)
    beats = [
        WorkerHeartbeat(worker_id="w1", machine_id="lab-2", active_tasks=1, last_seen=now, metadata=SNAPSHOT),
        WorkerHeartbeat(worker_id="w2", machine_id="lab-2", last_seen=now - timedelta(seconds=5), metadata=SNAPSHOT),
        WorkerHeartbeat(worker_id="w3", machine_id="old-box", last_seen=now - timedelta(hours=1), metadata={}),
    ]

    class Store:
        async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
            return beats

        async def machine_names(self) -> dict[str, str]:
            return {"lab-2": "Lab server 2"}

    orchestrator = SimpleNamespace(node_dispatcher=SimpleNamespace(store=Store()), active_executions={})
    found = {m["id"]: m for m in asyncio.run(service.machines(orchestrator))}
    assert found["lab-2"]["name"] == "Lab server 2" and found["old-box"]["name"] == "old-box"
    assert found["old-box"]["removable"] is True and found["lab-2"]["removable"] is False
    assert found["lab-2"]["status"] == "online" and found["lab-2"]["worker_count"] == 2
    assert found["lab-2"]["active_steps"] == 1 and found["lab-2"]["hardware"]["memory_gb"] == 32.0
    assert found["old-box"]["status"] == "lost" and found["old-box"]["usage"] is None
    assert found["old-box"]["hardware"]["cpu_count"] is None
    assert asyncio.run(service.machines(SimpleNamespace(node_dispatcher=None))) == []


def _shared_orchestrator(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, str], list[str]]:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    now = datetime.now(UTC)
    beats = [
        WorkerHeartbeat(worker_id="w1", machine_id="lab-2", last_seen=now, metadata=SNAPSHOT),
        WorkerHeartbeat(worker_id="w3", machine_id="old-box", last_seen=now - timedelta(hours=1), metadata={}),
    ]
    names: dict[str, str] = {}
    deleted: list[str] = []

    class Store:
        async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
            return beats

        async def machine_names(self) -> dict[str, str]:
            return names

        async def set_machine_name(self, machine_id: str, name: str | None) -> None:
            if name:
                names[machine_id] = name
            else:
                names.pop(machine_id, None)

        async def delete_machine(self, machine_id: str) -> int:
            deleted.append(machine_id)
            return 1

    return SimpleNamespace(node_dispatcher=SimpleNamespace(store=Store()), active_executions={}), names, deleted


def test_a_machine_can_be_renamed_and_a_lost_one_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, names, deleted = _shared_orchestrator(monkeypatch)
    asyncio.run(service.rename_machine(orchestrator, "lab-2", "  Lab two "))
    assert names == {"lab-2": "Lab two"}
    asyncio.run(service.rename_machine(orchestrator, "lab-2", ""))
    assert names == {}
    assert asyncio.run(service.remove_machine(orchestrator, "old-box")) == 1 and deleted == ["old-box"]


def test_an_online_or_unknown_machine_is_not_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    orchestrator, _, deleted = _shared_orchestrator(monkeypatch)
    with pytest.raises(service.MachineError, match="online"):
        asyncio.run(service.remove_machine(orchestrator, "lab-2"))
    with pytest.raises(service.MachineNotFoundError):
        asyncio.run(service.remove_machine(orchestrator, "nope"))
    assert deleted == []


def test_local_mode_has_nothing_to_edit_or_remove(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    with pytest.raises(service.MachineError, match="local mode"):
        asyncio.run(service.remove_machine(SimpleNamespace(), "x"))


def test_utilization_series_come_from_stored_samples(client: TestClient) -> None:
    store = samples.get_sample_store()
    gpu_box = {
        "id": "gpu-box",
        "status": "online",
        "usage": {"cpu_percent": 50.0, "memory_percent": 60.0, "gpu_percent": 87.0, "vram_percent": 40.0},
    }
    asyncio.run(store.record([gpu_box], at=datetime.now(UTC) - timedelta(days=8)))  # dropped by retention
    asyncio.run(store.record([gpu_box, {"id": "gone", "status": "lost", "usage": None}]))
    assert asyncio.run(samples.sample_once(SimpleNamespace(active_executions={}))) == 1

    cpu = {s["machine_id"]: s for s in client.get("/api/v1/compute/utilization?metric=cpu").json()}
    assert set(cpu) == {"gpu-box", hardware.machine_id()} and len(cpu["gpu-box"]["points"]) == 1
    gpu = client.get("/api/v1/compute/utilization").json()  # default metric gpu: the machine without a GPU is left out
    assert [(s["machine_id"], s["points"][0]["value"]) for s in gpu] == [("gpu-box", 87.0)]
    assert client.get("/api/v1/compute/utilization?hours=500").status_code == 422


def _node(node_id: str, status: NodeStatus, memory_gb: float) -> Any:
    return SimpleNamespace(
        id=node_id,
        name=node_id,
        status=status,
        type=SimpleNamespace(value="model_training"),
        config=SimpleNamespace(resources={"memory_gb": memory_gb}),
        job=None,
    )


def test_queue_lists_running_paused_and_waiting_steps() -> None:
    nodes = {
        "train": _node("train", NodeStatus.RUNNING, 18.0),
        "eval": _node("eval", NodeStatus.PENDING, 1.0),
        "done": _node("done", NodeStatus.COMPLETED, 1.0),
    }
    ctx = SimpleNamespace(
        execution_id="c1d2e3f4-0000-4000-8000-000000000012",
        status="running",
        run_number=12,
        project_id="p_1a2b3c4d5e6f",
        start_time=datetime.now(UTC),
        pipeline=SimpleNamespace(nodes=nodes),
    )
    orchestrator = SimpleNamespace(active_executions={ctx.execution_id: ctx})
    entries = {e["node_id"]: e for e in service.queue(orchestrator, {"p_1a2b3c4d5e6f": "Vision"})}
    assert set(entries) == {"train", "eval"}
    assert entries["train"]["state"] == "running" and entries["train"]["reserved_memory_gb"] == 18.0
    assert entries["train"]["label"] == "Run #12 · train" and entries["train"]["project_name"] == "Vision"
    assert entries["eval"]["state"] == "queued" and entries["eval"]["machine_id"] is None
    controls.apply(node_key(ctx.execution_id, "train"), "pause")
    try:
        assert service.queue(orchestrator, {})[0]["state"] == "paused"
    finally:
        controls.clear_prefix(f"node:{ctx.execution_id}")


def test_queue_route_and_admin_only(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.get("/api/v1/compute/queue").json() == []
    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    admin = {"Authorization": f"Bearer {token}"}
    dev = client.post("/api/v1/auth/users", json={"name": "Dev", "role": "developer"}, headers=admin).json()
    dev_token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": dev["id"]}, headers=admin).json()
    as_dev = {"Authorization": f"Bearer {dev_token['token']}"}
    for path in ("backends", "machines", "utilization", "queue", "costs"):
        assert client.get(f"/api/v1/compute/{path}", headers=as_dev).status_code == 403
    assert client.post("/api/v1/compute/machines/registrations", headers=as_dev).status_code == 403


def test_queue_shows_the_pool_the_unit_and_why_a_step_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    waiting = _node("train", NodeStatus.RUNNING, 18.0)
    waiting.job = SimpleNamespace(
        job_id="j1",
        job_type=None,
        metadata={"placement_wait": {"pool": "gpu", "reason": "waiting for a unit (pool gpu): 2 matching busy"}},
    )
    placed = _node("eval", NodeStatus.RUNNING, 1.0)
    placed.job = SimpleNamespace(job_id="j2", job_type=None, metadata={"placed_unit": "lab-box-1/gpu1"})
    cleaning = _node("clean", NodeStatus.PENDING, 1.0)
    cleaning.type = SimpleNamespace(value="data_processing")
    ctx = SimpleNamespace(
        execution_id="c1d2e3f4-0000-4000-8000-000000000013",
        status="running",
        run_number=13,
        project_id="p_1a2b3c4d5e6f",
        start_time=datetime.now(UTC),
        pipeline=SimpleNamespace(nodes={"train": waiting, "eval": placed, "clean": cleaning}),
    )
    entries = {e["node_id"]: e for e in service.queue(SimpleNamespace(active_executions={1: ctx}), {})}
    assert entries["train"]["pool"] == "gpu" and "2 matching busy" in entries["train"]["waiting_reason"]
    assert entries["train"]["unit_id"] is None
    assert entries["eval"]["unit_id"] == "lab-box-1/gpu1" and entries["eval"]["machine_id"] == "lab-box-1"
    assert entries["clean"]["pool"] == "cpu" and entries["clean"]["waiting_reason"] is None
