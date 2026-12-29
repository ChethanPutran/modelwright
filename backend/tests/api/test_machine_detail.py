"""One machine (D28): the detail of an online node, a heartbeat-only machine, a lost one, local mode and Redis down;
its live steps (gang steps included); the history of steps that ran on it, stored in indexed columns and backfilled
by migration 0038; a project member's read-only view; history retention; and worker log tails (phase 3)."""

from __future__ import annotations

import asyncio
import fnmatch
import sqlite3
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.api.routes import compute as compute_routes
from backend.common.enums import NodeStatus
from backend.core.pipeline.compute import hardware, log_tail, machine_detail, node_admin, samples, service
from backend.core.pipeline.compute.agent.agent import NodeAgent
from backend.core.pipeline.compute.node_store import NodeStore
from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node
from backend.core.pipeline.compute.plan import AgentHeartbeat, LogRequest, PlanChannel, PlanPublisher, UnitReport
from backend.core.pipeline.compute.reachability import ReachabilityCheck
from backend.core.pipeline.engine.orchestration.models import WorkerHeartbeat
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity import store as identity
from backend.core.tenancy.projects import DEFAULT_PROJECT
from backend.dependencies.admin import get_node_publisher
from backend.dependencies.ship import get_run_store
from backend.main import app

BASE = "/api/v1/compute"
NOW = datetime.now(UTC)
SNAPSHOT = {
    "hardware": {"cpu_count": 64, "memory_gb": 512.0, "gpus": [{"name": "A100", "memory_gb": 80.0}]},
    "usage": {"cpu_percent": 31.0, "memory_percent": 44.0, "gpu_percent": 63.0, "vram_percent": 55.0},
}


class FakeRedis:
    """The calls the plan channel makes (as in test_compute_nodes_api.py)."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    async def get(self, name: str) -> str | None:
        return self.values.get(name)

    async def set(self, name: str, value: str, ex: int | None = None) -> bool:
        self.values[name] = value
        return True

    async def delete(self, *names: str) -> int:
        return sum(self.values.pop(name, None) is not None for name in names)

    async def hset(self, name: str, key: str, value: str) -> int:
        self.hashes.setdefault(name, {})[key] = value
        return 1

    async def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))

    async def hdel(self, name: str, *keys: str) -> int:
        return sum(self.hashes.get(name, {}).pop(key, None) is not None for key in keys)

    async def scan_iter(self, match: str) -> AsyncIterator[str]:
        for key in list(self.values):
            if fnmatch.fnmatch(key, match):
                yield key


class WorkerStore:
    def __init__(self, beats: list[WorkerHeartbeat], down: bool = False) -> None:
        self.beats = beats
        self.down = down

    async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
        if self.down:
            raise RedisConnectionError("connection refused")
        return self.beats

    async def machine_names(self) -> dict[str, str]:
        return {"lab-2": "Lab server 2"}


def _beat(worker_id: str, unit: str | None, age_s: float = 0, active: int = 0, **meta: Any) -> WorkerHeartbeat:
    machine = str(meta.pop("machine", "lab-2"))
    metadata: dict[str, Any] = {**SNAPSHOT, **meta}
    if unit:
        metadata["unit_id"] = unit
    return WorkerHeartbeat(
        worker_id=worker_id,
        machine_id=unit.split("/")[0] if unit else machine,
        active_tasks=active,
        last_seen=datetime.now(UTC) - timedelta(seconds=age_s),  # not NOW: a full run gets here minutes after it
        metadata=metadata,
    )


def _queue_node(node_id: str, status: NodeStatus, **meta: Any) -> Any:
    return SimpleNamespace(
        id=node_id,
        name=node_id,
        status=status,
        type=SimpleNamespace(value="model_training"),
        config=SimpleNamespace(resources={"memory_gb": 18.0}),
        job=SimpleNamespace(job_id=f"job-{node_id}", job_type=None, metadata=meta),
    )


def _orchestrator(beats: list[WorkerHeartbeat], down: bool = False, nodes: dict[str, Any] | None = None) -> Any:
    ctx = SimpleNamespace(
        execution_id="e-12",
        status="running",
        run_number=12,
        project_id="p1",
        start_time=NOW,
        pipeline=SimpleNamespace(nodes=nodes or {}),
    )
    return SimpleNamespace(
        node_dispatcher=SimpleNamespace(store=WorkerStore(beats, down)), active_executions={"e-12": ctx}
    )


def _run(execution_id: str, steps: list[dict[str, Any]], number: int = 1, project: str = "p1") -> dict[str, Any]:
    return {
        "execution_id": execution_id,
        "pipeline_name": "pipe",
        "status": "completed",
        "started_at": NOW.isoformat(),
        "project_id": project,
        "run_number": number,
        "steps": steps,
    }


def _step(node_id: str, status: str, ended_min_ago: float, machine: str | None = "lab-2", **extra: Any) -> dict:
    ended = NOW - timedelta(minutes=ended_min_ago)
    return {
        "node_id": node_id,
        "name": node_id,
        "type": "model_training",
        "status": status,
        "started_at": (ended - timedelta(minutes=4)).isoformat(),
        "ended_at": ended.isoformat(),
        "placement": {"machine_id": machine, "unit_id": f"{machine}/gpu0"} if machine else None,
        **extra,
    }


@pytest.fixture
def run_store(tmp_path: Path) -> Iterator[RunStore]:
    store = RunStore(f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    asyncio.run(store.start())
    yield store
    asyncio.run(store.close())


@pytest.fixture
def publisher(tmp_path: Path) -> Iterator[PlanPublisher]:
    store = NodeStore(f"sqlite+aiosqlite:///{tmp_path / 'nodes.db'}")
    yield PlanPublisher(store, PlanChannel(FakeRedis()))
    asyncio.run(store.close())


@pytest.fixture
def shared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")


async def _add_node(publisher: PlanPublisher, *, report: bool = True) -> None:
    node = Node(id="lab-2", name="Lab server 2", gpus=[GpuInfo(index=0, name="A100", memory_gb=80.0)])
    units = [
        ComputeUnit.make("lab-2", "gpu0", gpus=[0], pools=["gpu"]),
        ComputeUnit.make("lab-2", "cpu0", pools=["cpu"], desired="stopped"),
    ]
    await publisher.save_node(node, units)
    if report:
        await publisher.channel.beat(
            AgentHeartbeat(
                node_id="lab-2",
                applied_version=1,
                units=[UnitReport(unit_id="lab-2/gpu0", state="running", pid=103436)],
                checks=[
                    ReachabilityCheck(name="redis", ok=True, detail="Redis answers"),
                    ReachabilityCheck(
                        name="artifact_store", ok=False, detail="redis://:hunter2@cache:6379 refused: InternalError"
                    ),
                ],
                checked_at=NOW,
            )
        )
        await publisher.channel.ack("lab-2", 1)


def test_an_online_node_shows_its_units_stale_workers_jobs_and_masked_checks(
    shared: None, publisher: PlanPublisher, run_store: RunStore
) -> None:
    asyncio.run(_add_node(publisher))
    beats = [_beat("lab-2/gpu0", "lab-2/gpu0", active=1, pools=["gpu"]), _beat("lab-2/w0", None, age_s=360)]
    queue = {
        "train": _queue_node("train", NodeStatus.RUNNING, placed_unit="lab-2/gpu0"),
        "gang": _queue_node(
            "gang", NodeStatus.RUNNING, placed_unit="other/gpu0", placed_units=["other/gpu0", "lab-2/gpu0"]
        ),
        "elsewhere": _queue_node("elsewhere", NodeStatus.RUNNING, placed_unit="other/gpu1"),
    }
    asyncio.run(run_store.save(_run("old", [_step("a", "failed", 30), _step("b", "completed", 60 * 30)])))
    found = asyncio.run(
        machine_detail.detail(_orchestrator(beats, nodes=queue), publisher, run_store, "lab-2", {"p1": "NLP"})
    )

    assert found["status"] == "online" and found["name"] == "Lab server 2"
    assert found["machine"]["worker_count"] == 1  # the stale w0 is not counted (ISS-0685)
    assert found["node"]["applied_version"] == 1
    assert sorted(e["node_id"] for e in found["current"]) == ["gang", "train"]
    assert found["current"][0]["project_name"] == "NLP"
    workers = {w["worker_id"]: w for w in found["workers"]}
    gpu0, cpu0, w0 = workers["lab-2/gpu0"], workers["lab-2/cpu0"], workers["lab-2/w0"]
    assert gpu0["state"] == "running" and gpu0["pid"] == 103436 and gpu0["active_steps"] == 1
    assert sorted(gpu0["current_job_ids"]) == ["job-gang", "job-train"]
    assert gpu0["actions"] == ["restart", "stop_now", "drain"] and cpu0["actions"] == ["start"]
    assert w0["stale"] is True and w0["state"] == "stale" and w0["actions"] == []
    assert found["checks"][1]["ok"] is False and "hunter2" not in found["checks"][1]["detail"]
    assert found["checks_at"] == NOW
    assert found["counts_24h"] == {"failed": 1}  # the step that ended 30 h ago is outside the window


def test_a_machine_that_is_not_a_node_shows_its_heartbeat_workers_without_actions(
    shared: None, publisher: PlanPublisher, run_store: RunStore
) -> None:
    beats = [_beat("gpu-box-7-a", None, machine="gpu-box-7", pools=["gpu"], pinned_gpus=[0])]
    found = asyncio.run(machine_detail.detail(_orchestrator(beats), publisher, run_store, "gpu-box-7", {}))
    assert found["node"] is None and found["status"] == "online" and found["name"] == "gpu-box-7"
    [worker] = found["workers"]
    assert worker["worker_id"] == "gpu-box-7-a" and worker["state"] == "healthy" and worker["actions"] == []
    assert worker["pools"] == ["gpu"] and worker["gpus"] == [0]


def test_a_lost_machine_keeps_its_last_values_and_one_nothing_names_is_404(
    shared: None, publisher: PlanPublisher, run_store: RunStore
) -> None:
    beats = [_beat("old-a", None, age_s=3600, machine="old-box")]
    found = asyncio.run(machine_detail.detail(_orchestrator(beats), publisher, run_store, "old-box", {}))
    assert found["status"] == "lost" and found["machine"]["removable"] is True
    assert found["machine"]["usage"] is None and found["machine"]["hardware"]["cpu_count"] == 64
    with pytest.raises(service.MachineNotFoundError):
        asyncio.run(machine_detail.detail(_orchestrator(beats), publisher, run_store, "nope", {}))


def test_with_redis_down_the_stored_history_is_still_shown(
    shared: None, publisher: PlanPublisher, run_store: RunStore
) -> None:
    asyncio.run(run_store.save(_run("r", [_step("a", "completed", 5)])))
    found = asyncio.run(machine_detail.detail(_orchestrator([], down=True), publisher, run_store, "lab-2", {}))
    assert found["status"] == "lost" and found["warning"] == machine_detail.HEARTBEATS_DOWN
    assert found["counts_24h"] == {"completed": 1} and found["workers"] == []


def test_a_node_whose_agent_never_reported_waits_for_it(
    shared: None, publisher: PlanPublisher, run_store: RunStore
) -> None:
    asyncio.run(_add_node(publisher, report=False))
    found = asyncio.run(machine_detail.detail(_orchestrator([]), publisher, run_store, "lab-2", {}))
    assert found["status"] == "waiting_for_agent" and [w["state"] for w in found["workers"]] == ["unknown", "stopped"]


def test_discovered_machines_carry_their_agents_checks(publisher: PlanPublisher) -> None:
    beat = AgentHeartbeat(
        node_id="gpu-box-7", checks=[ReachabilityCheck(name="artifact_store", ok=False, detail="InternalError")]
    )
    asyncio.run(publisher.channel.beat(beat))
    [found] = asyncio.run(node_admin.discovered(publisher.store, publisher.channel))
    assert found["checks"] == [{"name": "artifact_store", "ok": False, "detail": "InternalError", "warning": False}]


# -- history ------------------------------------------------------------------------------------------------------


def test_steps_record_where_and_when_they_ran(run_store: RunStore) -> None:
    steps = [_step(f"s{i}", "failed" if i == 2 else "completed", i) for i in range(5)]
    steps.append(_step("other", "completed", 1, machine="elsewhere"))
    steps.append({**_step("live", "running", 0), "ended_at": None})
    asyncio.run(run_store.save(_run("r1", steps, number=3)))

    page = asyncio.run(machine_detail.history(run_store, "lab-2", {"p1": "NLP"}, limit=2))
    assert [s["node_id"] for s in page["items"]] == ["s0", "s1"] and page["next_cursor"]
    first = page["items"][0]
    assert first["label"] == "Run #3 · s0" and first["project_name"] == "NLP" and first["unit_id"] == "lab-2/gpu0"
    assert first["duration_seconds"] == 240.0
    rest = asyncio.run(machine_detail.history(run_store, "lab-2", {}, limit=2, cursor=page["next_cursor"]))
    last = asyncio.run(machine_detail.history(run_store, "lab-2", {}, limit=2, cursor=rest["next_cursor"]))
    assert [s["node_id"] for s in rest["items"] + last["items"]] == ["s2", "s3", "s4"] and last["next_cursor"] is None

    failed = asyncio.run(machine_detail.history(run_store, "lab-2", {}, status="failed"))
    assert [s["node_id"] for s in failed["items"]] == ["s2"]
    recent = asyncio.run(machine_detail.history(run_store, "lab-2", {}, since=NOW - timedelta(minutes=2, seconds=30)))
    assert [s["node_id"] for s in recent["items"]] == ["s0", "s1", "s2"]
    with pytest.raises(machine_detail.MachineHistoryError):
        asyncio.run(machine_detail.history(run_store, "lab-2", {}, status="running"))
    with pytest.raises(machine_detail.MachineHistoryError):
        asyncio.run(machine_detail.history(run_store, "lab-2", {}, cursor="not-a-cursor"))


def test_an_error_is_cut_to_its_first_line(run_store: RunStore) -> None:
    error = "CUDA out of memory\nTraceback (most recent call last): ..."
    asyncio.run(run_store.save(_run("r1", [_step("a", "failed", 1, error=error)])))
    [step] = asyncio.run(machine_detail.history(run_store, "lab-2", {}))["items"]
    assert step["error"] == "CUDA out of memory"


@pytest.mark.asyncio
async def test_migration_fills_the_placement_of_stored_steps(tmp_path: Path) -> None:
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine

    from backend.core.platform.database.base import MIGRATIONS

    db = tmp_path / "runs.db"
    store = RunStore(f"sqlite+aiosqlite:///{db}")
    await store.start()
    await store.save(_run("r1", [_step("a", "completed", 3), _step("b", "completed", 2, machine=None)]))
    await store.close()
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    engine = create_engine(f"sqlite:///{db}")
    with engine.begin() as conn:
        config.attributes["connection"] = conn
        command.downgrade(config, "0037")  # as stored before D28: no placement columns
        command.upgrade(config, "head")
    engine.dispose()
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "select node_id, machine_id, unit_id, ended_at is not null from pipeline_steps order by node_id"
        ).fetchall()
    assert rows == [("a", "lab-2", "lab-2/gpu0", 1), ("b", None, None, 1)]


# -- routes ------------------------------------------------------------------------------------------------------


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_store: RunStore, publisher: PlanPublisher
) -> Iterator[TestClient]:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(samples.reset_sample_store())
    for name, value in (
        ("RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'other.db'}"),
        ("API_TOKENS", ""),
        ("OIDC_ISSUER", ""),
        ("ORCHESTRATION_BACKEND", "local"),
    ):
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(service, "snapshot", lambda: SNAPSHOT)
    app.dependency_overrides[get_run_store] = lambda: run_store
    app.dependency_overrides[get_node_publisher] = lambda: publisher
    yield TestClient(app)
    app.dependency_overrides.pop(get_run_store, None)
    app.dependency_overrides.pop(get_node_publisher, None)
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_audit_store())
    asyncio.run(samples.reset_sample_store())


def test_local_mode_shows_this_machine_and_its_in_process_worker(client: TestClient) -> None:
    host = hardware.machine_id()
    found = client.get(f"{BASE}/machines/{host}")
    assert found.status_code == 200, found.text
    body = found.json()
    assert body["status"] == "online" and body["node"] is None and body["machine"]["hardware"]["cpu_count"] == 64
    assert [w["worker_id"] for w in body["workers"]] == [f"{host}/api"] and body["workers"][0]["actions"] == []
    assert client.get(f"{BASE}/machines/not-this-one").status_code == 404
    assert client.get(f"{BASE}/machines/registrations").status_code == 200  # still the list, not a machine id


def test_the_routes_page_the_history_and_filter_the_usage(
    client: TestClient, run_store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(run_store.save(_run("r1", [_step("a", "completed", 2), _step("b", "failed", 1)])))
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    monkeypatch.setattr(compute_routes, "get_orchestrator", lambda: _orchestrator([_beat("lab-2/gpu0", "lab-2/gpu0")]))
    body = client.get(f"{BASE}/machines/lab-2").json()
    assert body["counts_24h"] == {"completed": 1, "failed": 1} and body["machine"]["registered"] is False

    page = client.get(f"{BASE}/machines/lab-2/steps", params={"limit": 1}).json()
    assert [s["node_id"] for s in page["items"]] == ["b"]
    more = client.get(f"{BASE}/machines/lab-2/steps", params={"limit": 1, "cursor": page["next_cursor"]}).json()
    assert [s["node_id"] for s in more["items"]] == ["a"] and more["next_cursor"] is None
    assert client.get(f"{BASE}/machines/lab-2/steps", params={"status": "nope"}).status_code == 422

    usage = {"cpu_percent": 10.0, "memory_percent": 20.0, "gpu_percent": 30.0, "vram_percent": 40.0}
    rows = [{"id": m, "status": "online", "usage": usage} for m in ("lab-2", "other")]
    asyncio.run(samples.get_sample_store().record(rows))
    series = client.get(f"{BASE}/utilization", params={"metric": "cpu", "machine_id": "lab-2"}).json()
    assert [s["machine_id"] for s in series] == ["lab-2"]


def test_a_project_member_sees_a_read_only_page_of_their_own_steps(
    client: TestClient, run_store: RunStore, publisher: PlanPublisher, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_add_node(publisher))
    mine = _run("r1", [_step("mine", "completed", 2)], project=DEFAULT_PROJECT)
    theirs = _run("r2", [_step("theirs", "failed", 1), _step("away", "completed", 1, machine="elsewhere")], 4, "p-x")
    for run in (mine, theirs):
        asyncio.run(run_store.save(run))
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    nodes = {"train": _queue_node("train", NodeStatus.RUNNING, placed_unit="lab-2/gpu0")}
    beats = [_beat("lab-2/gpu0", "lab-2/gpu0", active=1)]
    monkeypatch.setattr(compute_routes, "get_orchestrator", lambda: _orchestrator(beats, nodes=nodes))
    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    admin = {"Authorization": f"Bearer {token}"}
    store = identity.get_identity_store()
    dev = asyncio.run(store.create_user("Dev", "developer"))
    dev_token, _ = asyncio.run(store.create_token(dev["id"], "t"))
    as_dev = {"Authorization": f"Bearer {dev_token}"}

    full = client.get(f"{BASE}/machines/lab-2", headers=admin).json()
    assert full["read_only"] is False and full["node"] is not None and full["current"]
    page = client.get(f"{BASE}/machines/lab-2", headers=as_dev)
    assert page.status_code == 200, page.text
    body = page.json()
    assert body["read_only"] is True and body["node"] is None and body["checks"] == [] and body["current"] == []
    assert body["counts_24h"] == {"completed": 1} and body["machine"]["editable"] is False
    assert body["workers"] and all(w["actions"] == [] and w["current_job_ids"] == [] for w in body["workers"])
    assert all(w["log"] is False for w in body["workers"])  # logs are for platform admins
    steps = client.get(f"{BASE}/machines/lab-2/steps", headers=as_dev).json()
    assert [s["node_id"] for s in steps["items"]] == ["mine"]
    # A machine only other projects used is not theirs to see; the admin sees it.
    assert client.get(f"{BASE}/machines/elsewhere", headers=as_dev).status_code == 404
    assert client.get(f"{BASE}/machines/elsewhere", headers=admin).status_code == 200
    assert client.get(f"{BASE}/utilization", params={"metric": "cpu"}, headers=as_dev).status_code == 403
    assert client.patch(f"{BASE}/machines/lab-2", json={"name": "x"}, headers=as_dev).status_code == 403


def test_machine_history_keeps_the_days_the_admin_set(run_store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    old, new = _step("old", "completed", 3 * 24 * 60), _step("new", "completed", 1)
    asyncio.run(run_store.save(_run("r1", [old, new])))
    assert asyncio.run(run_store.forget_placements(0)) == 0  # 0 keeps everything
    monkeypatch.setattr(settings, "COMPUTE_MACHINE_HISTORY_DAYS", 2)
    # Hidden at once, before start-up clears it.
    page = asyncio.run(machine_detail.history(run_store, "lab-2", {}, since=NOW - timedelta(days=30)))
    assert [s["node_id"] for s in page["items"]] == ["new"]
    assert asyncio.run(run_store.forget_placements(2)) == 1
    monkeypatch.setattr(settings, "COMPUTE_MACHINE_HISTORY_DAYS", 0)
    page = asyncio.run(machine_detail.history(run_store, "lab-2", {}))
    assert [s["node_id"] for s in page["items"]] == ["new"]
    [run] = asyncio.run(run_store.list(limit=10))
    assert {s["node_id"] for s in run["steps"]} == {"old", "new"}  # the run keeps its steps


# -- worker log tail (phase 3) -------------------------------------------------------------------------------------


class LogLauncher:
    """A launcher that keeps its units' logs in memory."""

    id = "process"

    def __init__(self, logs: dict[str, str]) -> None:
        self.logs = logs

    def tail(self, unit_id: str, lines: int) -> log_tail.Tail:
        if unit_id not in self.logs:
            raise FileNotFoundError(unit_id)
        return log_tail.cut(self.logs[unit_id].encode(), lines)


class NoLogLauncher:
    id = "kubernetes"


def test_a_log_tail_is_the_last_whole_lines_within_64_kb(tmp_path: Path) -> None:
    path = tmp_path / "unit.log"
    path.write_bytes(b"one\ntwo\nthree\n")
    assert log_tail.read_tail(path, 10) == log_tail.Tail("one\ntwo\nthree", truncated=False, size_bytes=14)
    assert log_tail.read_tail(path, 2).text == "two\nthree"
    path.write_bytes(b"x" * 100 + b"\n" + b"line\n" * 20_000)
    big = log_tail.read_tail(path, log_tail.MAX_TAIL_LINES)
    assert big.truncated and big.size_bytes == 100_101 and set(big.text.splitlines()) == {"line"}
    assert len(big.text.encode()) <= log_tail.MAX_TAIL_BYTES
    with pytest.raises(FileNotFoundError):
        log_tail.read_tail(tmp_path / "none.log", 5)


def test_the_agent_answers_log_requests_redacted() -> None:
    async def scenario() -> None:
        channel = PlanChannel(FakeRedis())
        log = "start\nredis://:hunter2@cache:6379 refused\nepoch 3"
        agent = NodeAgent("lab-2", LogLauncher({"lab-2/gpu0": log}), channel=channel)  # type: ignore[arg-type]
        await channel.request_log("lab-2", "lab-2/gpu0", LogRequest(request_id="r1", lines=2))
        await channel.request_log("lab-2", "lab-2/cpu9", LogRequest(request_id="r2", lines=5))
        await agent.answer_log_requests(await channel.take_log_requests("lab-2"))
        one = await channel.log_reply("r1")
        assert one is not None and one.available and one.truncated
        assert one.text == "redis://***@cache:6379 refused\nepoch 3"
        assert await channel.log_reply("r1") is None  # read once
        two = await channel.log_reply("r2")
        assert two is not None and not two.available and "no log" in two.detail
        assert await channel.take_log_requests("lab-2") == {}
        other = NodeAgent("lab-2", NoLogLauncher(), channel=channel)  # type: ignore[arg-type]
        reply = other.read_log("lab-2/gpu0", LogRequest(request_id="r3", lines=5))
        assert not reply.available and "kubernetes runtime" in reply.detail

    asyncio.run(scenario())


def test_the_api_asks_the_agent_and_redacts_every_projects_secrets(shared: None, publisher: PlanPublisher) -> None:
    async def scenario() -> None:
        await _add_node(publisher)  # its agent reports
        logs = {"lab-2/gpu0": "token sk-live-abcdef used"}
        agent = NodeAgent("lab-2", LogLauncher(logs), channel=publisher.channel)  # type: ignore[arg-type]

        async def answer() -> None:
            while not (requests := await publisher.channel.take_log_requests("lab-2")):
                await asyncio.sleep(0.05)
            await agent.answer_log_requests(requests)

        task = asyncio.create_task(answer())
        found = await machine_detail.worker_log(
            publisher, "lab-2", "gpu0", 50, lambda text: text.replace("sk-live-abcdef", "***")
        )
        await task
        assert found["available"] and found["text"] == "token *** used" and found["source"] == "agent"
        with pytest.raises(machine_detail.WorkerLogTimeoutError):  # nobody answers
            await machine_detail.worker_log(publisher, "lab-2", "gpu0", 50, str, wait=0.3)
        with pytest.raises(machine_detail.WorkerLogUnavailableError):  # no agent there
            await machine_detail.worker_log(publisher, "elsewhere", "gpu0", 50, str)

    asyncio.run(scenario())
    found = asyncio.run(
        machine_detail.detail(_orchestrator([_beat("lab-2/gpu0", "lab-2/gpu0")]), publisher, RunStoreStub(), "lab-2", {})
    )
    assert [w["log"] for w in found["workers"]] == [True, True]


class RunStoreStub:
    async def ran_on(self, machine_id: str, projects: Any = None) -> bool:
        return False

    async def step_counts_on(self, machine_id: str, since: datetime, projects: Any = None) -> dict[str, int]:
        return {}


def test_the_local_workers_log_is_the_apis_own_and_reading_it_is_audited(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "app.log").write_text("boot\nusing redis://:pw123456@cache:6379\n", encoding="utf-8")
    monkeypatch.setattr(settings, "LOG_PATH", logs)
    token = auth.new_token()
    monkeypatch.setattr(settings, "API_TOKENS", auth.hash_token(token))
    admin = {"Authorization": f"Bearer {token}"}
    store = identity.get_identity_store()
    dev = asyncio.run(store.create_user("Dev", "developer"))
    dev_token, _ = asyncio.run(store.create_token(dev["id"], "t"))
    host = hardware.machine_id()

    found = client.get(f"{BASE}/machines/{host}/workers/api/log", headers=admin)
    assert found.status_code == 200, found.text
    body = found.json()
    assert body["source"] == "api" and body["text"] == "boot\nusing redis://***@cache:6379" and not body["truncated"]
    assert client.get(f"{BASE}/machines/{host}/workers/gpu0/log", headers=admin).status_code == 404
    as_dev = {"Authorization": f"Bearer {dev_token}"}
    assert client.get(f"{BASE}/machines/{host}/workers/api/log", headers=as_dev).status_code == 403
    page = client.get(f"{BASE}/machines/{host}", headers=admin).json()
    assert [(w["unit"], w["log"]) for w in page["workers"]] == [("api", True)]
    assert client.get(f"{BASE}/machines/{host}", headers=as_dev).status_code == 404  # no step of theirs ran here
    events = client.get("/api/v1/audit/events", params={"resource_type": "machine"}, headers=admin).json()["items"]
    outcomes = {e["outcome"] for e in events if e["action"] == "machine_log_viewed"}
    assert {"success", "denied"} <= outcomes
