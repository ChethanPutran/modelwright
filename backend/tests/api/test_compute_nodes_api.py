"""The compute node API (D23 phase 2c): nodes with their worker plans, plan validation, unit actions, runtimes, the
agent of this machine, and admin-only access."""

from __future__ import annotations

import asyncio
import fnmatch
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from first_party_plugins import registered

from backend.core.pipeline.compute import node_admin
from backend.core.pipeline.compute.node_store import NodeStore
from backend.core.pipeline.compute.nodes import GpuInfo
from backend.core.pipeline.compute.plan import AgentHeartbeat, PlanChannel, PlanPublisher, UnitReport
from backend.core.pipeline.compute.reachability import ReachabilityCheck
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.dependencies.admin import get_node_publisher
from backend.main import app

BASE = "/api/v1/compute"


class FakeRedis:
    """The calls the plan channel makes (as in tests/shared_memory/test_compute_nodes.py)."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expiry: dict[str, int | None] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    async def get(self, name: str) -> str | None:
        return self.values.get(name)

    async def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self.values[name] = value
        self.expiry[name] = ex
        return True

    async def delete(self, *names: str) -> int:
        return sum(self.values.pop(name, None) is not None for name in names)

    async def hset(self, name: str, key: str, value: str) -> int:
        self.hashes.setdefault(name, {})[key] = value
        return 1

    async def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    async def hdel(self, name: str, *keys: str) -> int:
        found = self.hashes.get(name, {})
        return sum(found.pop(key, None) is not None for key in keys)

    async def scan_iter(self, match: str) -> AsyncIterator[str]:
        for key in list(self.values):
            if fnmatch.fnmatch(key, match):
                yield key


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, redis: FakeRedis) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    for name, value in (
        ("RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"),
        ("API_TOKENS", ""),
        ("OIDC_ISSUER", ""),
        ("ORCHESTRATION_BACKEND", "shared_memory"),
    ):
        monkeypatch.setattr(settings, name, value)
    store = NodeStore(f"sqlite+aiosqlite:///{tmp_path / 'nodes.db'}")
    app.dependency_overrides[get_node_publisher] = lambda: PlanPublisher(store, PlanChannel(redis))
    yield TestClient(app)
    app.dependency_overrides.pop(get_node_publisher, None)
    asyncio.run(store.close())
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())


GPUS = [{"index": 0, "name": "A100", "memory_gb": 80.0}, {"index": 1, "name": "A100", "memory_gb": 80.0}]


def _add(client: TestClient, **body: Any) -> Any:
    return client.post(f"{BASE}/nodes", json={"id": "lab-box-1", "gpus": GPUS, **body})


def test_a_new_node_gets_the_auto_layout_and_its_plan_is_published(client: TestClient, redis: FakeRedis) -> None:
    created = _add(client, name="Lab box 1")
    assert created.status_code == 201, created.text
    node = created.json()
    assert [u["name"] for u in node["units"]] == ["gpu0", "gpu1", "cpu0"]
    assert node["status"] == "waiting_for_agent" and node["plan_version"] == 1 and node["applied_version"] is None
    assert node["units"][0]["state"] == "unknown" and node["runtime_resolved"] == "process"
    assert "compute:plan:lab-box-1" in redis.values
    assert _add(client).status_code == 409  # already exists

    listed = client.get(f"{BASE}/nodes").json()
    assert [n["id"] for n in listed] == ["lab-box-1"]


def test_the_view_joins_the_plan_with_what_the_agent_reports(client: TestClient, redis: FakeRedis) -> None:
    _add(client)
    beat = AgentHeartbeat(
        node_id="lab-box-1",
        applied_version=1,
        units=[UnitReport(unit_id="lab-box-1/gpu0", state="crash_loop", restarts=4, message="exited 5 times")],
        checks=[ReachabilityCheck(name="artifact_store", ok=False, detail="The artifact store failed: denied")],
    )

    async def report() -> None:
        channel = PlanChannel(redis)
        await channel.beat(beat)
        await channel.ack("lab-box-1", 1)

    asyncio.run(report())
    node = client.get(f"{BASE}/nodes/lab-box-1").json()
    assert node["status"] == "online" and node["applied_version"] == 1
    gpu0 = node["units"][0]
    assert gpu0["state"] == "crash_loop" and gpu0["restarts"] == 4 and gpu0["message"] == "exited 5 times"
    assert node["checks"] == [
        {"name": "artifact_store", "ok": False, "detail": "The artifact store failed: denied", "warning": False}
    ]
    assert client.get(f"{BASE}/nodes/nope").status_code == 404


def test_plans_that_break_the_rules_are_refused_with_every_problem(client: TestClient) -> None:
    _add(client)
    shared = [{"name": "a", "gpus": [0]}, {"name": "b", "gpus": [0, 5]}]
    refused = client.put(f"{BASE}/nodes/lab-box-1/units", json=shared)
    assert refused.status_code == 422
    problems = refused.json()["detail"]["problems"]
    assert any("GPU 0 is used by a, b" in p for p in problems) and any("GPU 5" in p for p in problems)

    # Turning on sharing makes overlapping units valid once their memory fractions fit.
    assert client.patch(f"{BASE}/nodes/lab-box-1", json={"allow_gpu_sharing": True}).status_code == 200
    halves = [
        {"name": "a", "gpus": [0], "gpu_memory_fraction": 0.5},
        {"name": "b", "gpus": [0], "gpu_memory_fraction": 0.5},
    ]
    saved = client.put(f"{BASE}/nodes/lab-box-1/units", json=halves)
    assert saved.status_code == 200 and saved.json()["plan_version"] == 2
    # Sharing cannot be turned off while units share a GPU.
    assert client.patch(f"{BASE}/nodes/lab-box-1", json={"allow_gpu_sharing": False}).status_code == 422
    bad_pool = client.put(f"{BASE}/nodes/lab-box-1/units", json=[{"name": "a", "pools": ["tpu"]}])
    assert bad_pool.status_code == 422


def test_unit_actions_drain_and_start_change_the_plan_and_the_rest_go_to_the_agent(
    client: TestClient, redis: FakeRedis
) -> None:
    _add(client)
    drained = client.post(f"{BASE}/nodes/lab-box-1/units/gpu1/actions", json={"action": "drain"}).json()
    assert {u["name"]: u["desired"] for u in drained["units"]}["gpu1"] == "stopped" and drained["plan_version"] == 2
    started = client.post(f"{BASE}/nodes/lab-box-1/units/gpu1/actions", json={"action": "start"}).json()
    assert {u["name"]: u["desired"] for u in started["units"]}["gpu1"] == "running"

    assert client.post(f"{BASE}/nodes/lab-box-1/units/gpu0/actions", json={"action": "restart"}).status_code == 200
    assert redis.hashes["compute:actions:lab-box-1"] == {"lab-box-1/gpu0": "restart"}
    assert client.post(f"{BASE}/nodes/lab-box-1/units/zz/actions", json={"action": "restart"}).status_code == 404
    assert client.post(f"{BASE}/nodes/lab-box-1/units/gpu0/actions", json={"action": "reboot"}).status_code == 422


def test_removing_a_node_withdraws_its_plan(client: TestClient, redis: FakeRedis) -> None:
    _add(client)
    assert client.delete(f"{BASE}/nodes/lab-box-1").status_code == 204
    assert "compute:plan:lab-box-1" not in redis.values
    assert client.delete(f"{BASE}/nodes/lab-box-1").status_code == 404


def test_this_machine_detects_its_gpus_and_starts_its_agent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []
    monkeypatch.setattr(node_admin, "start_local_agent", lambda node_id: started.append(node_id) or 4242)
    monkeypatch.setattr(
        "backend.core.pipeline.compute.agent.agent.detect_gpus", lambda: [GpuInfo(index=0, name="RTX 4090")]
    )
    monkeypatch.setattr("backend.core.pipeline.compute.hardware.machine_id", lambda: "workstation")
    created = client.post(f"{BASE}/nodes", json={"kind": "local"})
    assert created.status_code == 201, created.text
    assert started == ["workstation"] and created.json()["id"] == "workstation"
    assert client.post(f"{BASE}/nodes", json={"kind": "registered"}).status_code == 422
    assert [u["name"] for u in created.json()["units"]] == ["gpu0", "cpu0"]


def test_nodes_need_shared_workers_and_runtimes_list_what_they_need(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with registered("modelwright-distributed"):  # the kubernetes runtime
        runtimes = {r["id"]: r for r in client.get(f"{BASE}/runtimes").json()}
    assert runtimes["process"]["available"] and runtimes["auto"]["available"]
    assert runtimes["docker"]["available"] and "COMPUTE_WORKER_IMAGE" in runtimes["docker"]["reason"]
    assert runtimes["kubernetes"]["available"] and "ARTIFACT_STORE=s3" in runtimes["kubernetes"]["reason"]
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "local")
    refused = _add(client)
    assert refused.status_code == 409 and "shared workers" in refused.json()["detail"]


def test_node_routes_are_for_admins_only(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    admin = {"Authorization": f"Bearer {token}"}
    dev = client.post("/api/v1/auth/users", json={"name": "Dev", "role": "developer"}, headers=admin).json()
    dev_token = client.post("/api/v1/auth/tokens", json={"name": "t", "user_id": dev["id"]}, headers=admin).json()
    as_dev = {"Authorization": f"Bearer {dev_token['token']}"}
    assert client.get(f"{BASE}/nodes", headers=as_dev).status_code == 403
    assert client.get(f"{BASE}/runtimes", headers=as_dev).status_code == 403
    assert client.post(f"{BASE}/nodes", json={"id": "x"}, headers=as_dev).status_code == 403
    assert client.put(f"{BASE}/nodes/x/units", json=[], headers=as_dev).status_code == 403
    assert client.delete(f"{BASE}/nodes/x", headers=as_dev).status_code == 403
    assert client.get(f"{BASE}/nodes", headers=admin).status_code == 200


def test_machines_whose_agent_reports_but_are_not_nodes_are_discovered(client: TestClient, redis: FakeRedis) -> None:
    async def report(node_id: str) -> None:
        await PlanChannel(redis).beat(AgentHeartbeat(node_id=node_id, gpus=[{"index": 0, "name": "L4"}]))

    asyncio.run(report("gpu-box-7"))
    asyncio.run(report("lab-box-1"))
    _add(client)
    found = client.get(f"{BASE}/nodes/discovered").json()
    assert [(d["id"], d["gpus"][0]["name"]) for d in found] == [("gpu-box-7", "L4")]


def test_the_reachability_check_reports_redis_the_store_and_shared_data(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from backend.api.routes import compute as routes
    from backend.core.pipeline.compute.reachability import ReachabilityCheck as Check

    async def redis_ok(url: str) -> list[Check]:
        return [Check(name="redis", ok=True, detail="Redis answers")]

    monkeypatch.setattr(routes, "check_redis", redis_ok)
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    monkeypatch.setattr(settings, "ARTIFACT_STORE", "local")
    _add(client, kind="registered")
    checks = {c["name"]: c for c in client.post(f"{BASE}/machines/reachability").json()}
    assert checks["redis"]["ok"] and checks["artifact_store"]["ok"]
    assert not checks["shared_data"]["ok"] and checks["shared_data"]["warning"]
    assert "lab-box-1" in checks["shared_data"]["detail"]


def test_a_unit_reserved_for_projects_keeps_them_in_its_plan(client: TestClient, redis: FakeRedis) -> None:
    _add(client)
    units = [{"name": "gpu0", "gpus": [0], "pools": ["gpu"], "project_ids": ["vision", " vision", ""]}]
    saved = client.put(f"{BASE}/nodes/lab-box-1/units", json=units)
    assert saved.status_code == 200
    assert saved.json()["units"][0]["project_ids"] == ["vision"]
    plan = asyncio.run(PlanChannel(redis).read("lab-box-1"))
    assert plan is not None and plan.units[0].project_ids == ["vision"]
