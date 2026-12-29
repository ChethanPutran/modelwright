"""The node agent and its process launcher (D23 phase 1c): units pinned to their GPUs, restarts with backoff, the
crash-loop limit, drains, adoption after an agent restart, and the worker identity in heartbeats."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from first_party_plugins import without_plugin_entries

from backend.core.pipeline.compute import service
from backend.core.pipeline.compute.agent import agent as agent_module
from backend.core.pipeline.compute.agent.agent import (
    CRASH_LOOP_LIMIT,
    NodeAgent,
    UnitState,
    fallback_units,
    worker_command,
    worker_env,
)
from backend.core.pipeline.compute.agent.launchers import LauncherUnavailableError, launcher_for
from backend.core.pipeline.compute.agent.launchers.base import EXIT_CODE_UNKNOWN, Availability, Handle
from backend.core.pipeline.compute.agent.launchers.process import ProcessLauncher
from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node, Runtime
from backend.core.pipeline.compute.plan import NodePlan, PlanChannel
from backend.core.pipeline.engine.orchestration.models import WorkerHeartbeat
from backend.core.pipeline.engine.orchestration.worker import SharedMemoryWorker
from backend.core.platform.config import settings

from .test_compute_nodes import FakeRedis

NODE = "lab-box-1"


class FakeLauncher:
    """Records starts and stops; a test ends a worker with ``exit``."""

    id: ClassVar[str] = "process"

    def __init__(self) -> None:
        self.started: list[tuple[ComputeUnit, list[str], dict[str, str]]] = []
        self.stopped: list[tuple[str, bool]] = []
        self.exit_codes: dict[int, int] = {}
        self.adoptable: list[tuple[Handle, ComputeUnit]] = []
        self.forgotten: list[str] = []
        self._next_pid = 100

    def availability(self) -> Availability:
        return Availability(True)

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        self._next_pid += 1
        self.started.append((unit, command, env))
        return Handle(unit_id=unit.id, pid=self._next_pid)

    def stop(self, handle: Handle, graceful: bool) -> None:
        self.stopped.append((handle.unit_id, graceful))

    def status(self, handle: Handle) -> int | None:
        return self.exit_codes.get(handle.pid)

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        return [(h, u) for h, u in self.adoptable if u.node_id == node_id]

    def forget(self, handle: Handle) -> None:
        self.forgotten.append(handle.unit_id)

    def exit(self, agent: NodeAgent, unit_id: str, code: int = 1) -> None:
        handle = agent.units[unit_id].handle
        assert handle is not None
        self.exit_codes[handle.pid] = code


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _plan(*units: ComputeUnit, version: int = 1) -> NodePlan:
    return NodePlan(version=version, node=Node(id=NODE), units=list(units))


def _agent(launcher: FakeLauncher, clock: Clock, gpus: int = 2, layout: str = "single") -> NodeAgent:
    agent = NodeAgent(
        NODE,
        launcher,
        clock=clock,
        python="/venv/bin/python",
        base_env={"REDIS_URL": "redis://r:6379/0", "MW_JOIN_TOKEN": "mwj_x", "CUDA_VISIBLE_DEVICES": "0,1,2,3"},
        read_gpus=lambda: [GpuInfo(index=i) for i in range(gpus)],
        layout=layout,
    )
    agent.refresh_gpus()
    return agent


def test_two_units_start_pinned_to_their_own_gpus() -> None:
    launcher, clock = FakeLauncher(), Clock()
    agent = _agent(launcher, clock)
    w0 = ComputeUnit.make(NODE, "w0", gpus=[0])
    w1 = ComputeUnit.make(NODE, "w1", gpus=[1], pools=["gpu", "cpu"])
    cpu = ComputeUnit.make(NODE, "cpu0")

    agent.reconcile(_plan(w0, w1, cpu))

    started = {unit.name: (command, env) for unit, command, env in launcher.started}
    assert started["w0"][1]["CUDA_VISIBLE_DEVICES"] == "0" and started["w1"][1]["CUDA_VISIBLE_DEVICES"] == "1"
    assert started["cpu0"][1]["CUDA_VISIBLE_DEVICES"] == ""  # a CPU unit sees no GPU
    assert started["w0"][1]["MW_JOIN_TOKEN"] == "mwj_x" and started["w0"][1]["REDIS_URL"] == "redis://r:6379/0"
    command = started["w1"][0]
    assert command[:4] == ["/venv/bin/python", "-m", agent_module.RUNNER_MODULE, "pipeline-worker"]
    assert command[4:] == [
        "--worker-id", "lab-box-1/w1", "--unit-id", "lab-box-1/w1",
        "--machine-id", NODE, "--gpus", "1", "--pools", "gpu,cpu",
    ]  # fmt: skip
    assert "--gpus" in started["cpu0"][0] and started["cpu0"][0][started["cpu0"][0].index("--gpus") + 1] == "none"
    assert {u.state for u in agent.units.values()} == {UnitState.RUNNING} and agent.applied_version == 1

    # Reconciling the same plan again starts nothing more.
    agent.reconcile(_plan(w0, w1, cpu))
    assert len(launcher.started) == 3


def test_a_killed_unit_is_restarted_after_a_growing_backoff() -> None:
    launcher, clock = FakeLauncher(), Clock()
    agent = _agent(launcher, clock)
    w0, w1 = ComputeUnit.make(NODE, "w0", gpus=[0]), ComputeUnit.make(NODE, "w1", gpus=[1])
    plan = _plan(w0, w1)
    agent.reconcile(plan)

    launcher.exit(agent, w0.id, code=-9)
    agent.reconcile(plan)
    entry = agent.units[w0.id]
    assert entry.state == UnitState.BACKOFF and entry.last_exit_code == -9 and "restarting in 2 s" in entry.message
    assert agent.units[w1.id].state == UnitState.RUNNING  # the other unit is untouched
    assert len(launcher.started) == 2

    clock.now += 2
    agent.reconcile(plan)
    assert entry.state == UnitState.RUNNING and entry.restarts == 1 and len(launcher.started) == 3
    assert launcher.started[-1][0] == w0

    launcher.exit(agent, w0.id)
    clock.now += 1
    agent.reconcile(plan)
    assert "restarting in 4 s" in entry.message
    clock.now += 3
    agent.reconcile(plan)
    assert entry.state == UnitState.BACKOFF  # not yet
    clock.now += 1
    agent.reconcile(plan)
    assert entry.state == UnitState.RUNNING and entry.restarts == 2


def test_restarts_stop_at_the_crash_loop_limit_until_the_unit_changes() -> None:
    launcher, clock = FakeLauncher(), Clock()
    agent = _agent(launcher, clock)
    w0 = ComputeUnit.make(NODE, "w0", gpus=[0])
    plan = _plan(w0)
    agent.reconcile(plan)

    for _ in range(CRASH_LOOP_LIMIT):
        launcher.exit(agent, w0.id, code=3)
        agent.reconcile(plan)
        clock.now += 61  # past any backoff
        agent.reconcile(plan)

    entry = agent.units[w0.id]
    assert entry.state == UnitState.CRASH_LOOP and "exit code 3" in entry.message
    assert len(launcher.started) == CRASH_LOOP_LIMIT
    clock.now += 3600
    agent.reconcile(plan)
    assert len(launcher.started) == CRASH_LOOP_LIMIT  # still not restarted

    changed = ComputeUnit.make(NODE, "w0", gpus=[1])
    agent.reconcile(_plan(changed, version=2))
    assert entry.state == UnitState.RUNNING and launcher.started[-1][0] == changed


def test_a_removed_unit_drains_and_a_changed_one_restarts_after_draining() -> None:
    launcher, clock = FakeLauncher(), Clock()
    agent = _agent(launcher, clock)
    w0, w1 = ComputeUnit.make(NODE, "w0", gpus=[0]), ComputeUnit.make(NODE, "w1", gpus=[1])
    agent.reconcile(_plan(w0, w1))

    # w1 removed and w0 moved to GPU 1: both are asked to finish their step (SIGTERM), nothing is killed.
    moved = ComputeUnit.make(NODE, "w0", gpus=[1])
    agent.reconcile(_plan(moved, version=2))
    assert sorted(launcher.stopped) == [(w0.id, True), (w1.id, True)]
    assert agent.units[w0.id].state == UnitState.DRAINING and agent.units[w1.id].state == UnitState.DRAINING
    assert len(launcher.started) == 2  # the new w0 waits for the old one

    agent.reconcile(_plan(moved, version=2))
    assert len(launcher.stopped) == 2  # draining is asked once

    launcher.exit(agent, w0.id, code=0)
    launcher.exit(agent, w1.id, code=0)
    agent.reconcile(_plan(moved, version=2))
    assert w1.id not in agent.units and set(launcher.forgotten) == {w0.id, w1.id}
    assert agent.units[w0.id].state == UnitState.RUNNING and launcher.started[-1][0] == moved
    assert launcher.started[-1][2]["CUDA_VISIBLE_DEVICES"] == "1"

    # Setting a unit to "stopped" drains it too; "stop now" kills its process group.
    agent.reconcile(_plan(moved.model_copy(update={"desired": "stopped"}), version=3))
    assert launcher.stopped[-1] == (w0.id, True)
    assert agent.stop_now(w0.id) is True and launcher.stopped[-1] == (w0.id, False)


def test_without_a_plan_the_agent_runs_one_worker_or_the_auto_layout() -> None:
    launcher, clock = FakeLauncher(), Clock()
    agent = _agent(launcher, clock)
    agent.reconcile(None)
    (unit, _, env), = launcher.started  # fmt: skip
    assert unit.gpus == [0, 1] and unit.pools == ["gpu", "cpu", "deploy"] and env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert agent.applied_version is None

    auto = FakeLauncher()
    _agent(auto, clock, layout="auto").reconcile(None)
    assert [(u.name, u.gpus) for u, _, _ in auto.started] == [("gpu0", [0]), ("gpu1", [1]), ("cpu0", [])]
    assert [u.name for u in fallback_units(NODE, [], "single")] == ["w0"]
    with pytest.raises(ValueError, match="layout"):
        NodeAgent(NODE, FakeLauncher(), layout="many")


def test_an_agent_that_restarts_adopts_running_workers_and_drains_removed_ones() -> None:
    launcher, clock = FakeLauncher(), Clock()
    w0, gone = ComputeUnit.make(NODE, "w0", gpus=[0]), ComputeUnit.make(NODE, "old", gpus=[1])
    launcher.adoptable = [(Handle(w0.id, 41, adopted=True), w0), (Handle(gone.id, 42, adopted=True), gone)]
    agent = _agent(launcher, clock)

    agent.adopt()
    agent.reconcile(_plan(w0, version=7))

    assert launcher.started == []  # w0 already runs
    assert launcher.stopped == [(gone.id, True)]
    assert agent.units[w0.id].handle is not None and agent.units[w0.id].handle.pid == 41


def test_a_unit_whose_runtime_is_not_built_shows_why() -> None:
    class Unavailable(FakeLauncher):
        def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
            raise LauncherUnavailableError("the kubernetes runtime is planned (D23 phase 7)")

    agent = _agent(Unavailable(), Clock())
    agent.reconcile(_plan(ComputeUnit.make(NODE, "w0")))
    report = agent.heartbeat().units[0]
    assert report.state == "failed" and "planned" in report.message
    assert launcher_for(Runtime.AUTO).id == "process"
    assert launcher_for(Runtime.DOCKER).id == "docker"
    with without_plugin_entries("compute_runtime"), pytest.raises(LauncherUnavailableError, match="Distributed plugin"):
        launcher_for(Runtime.KUBERNETES)


def test_a_shared_gpu_unit_gets_its_memory_fraction() -> None:
    unit = ComputeUnit.make(NODE, "half", gpus=[0], gpu_memory_fraction=0.5)
    assert worker_env(unit, {"MW_GPU_MEMORY_FRACTION": "0.9"})["MW_GPU_MEMORY_FRACTION"] == "0.5"
    assert "MW_GPU_MEMORY_FRACTION" not in worker_env(ComputeUnit.make(NODE, "full", gpus=[0]), {})
    assert worker_command(unit, "py")[-2:] == ["--pools", "gpu"]


def test_the_agent_reads_its_plan_acks_it_and_reports_its_units() -> None:
    async def scenario() -> None:
        redis = FakeRedis()
        channel = PlanChannel(redis)
        launcher, clock = FakeLauncher(), Clock()
        agent = _agent(launcher, clock)
        agent.channel = channel
        node = Node(id=NODE, gpus=[GpuInfo(index=0), GpuInfo(index=1)])
        await channel.publish(node, [ComputeUnit.make(NODE, "w0", gpus=[0])], version=4)

        await agent.step()

        assert await channel.applied(NODE) == 4
        beat = await channel.agent(NODE)
        assert beat is not None and beat.applied_version == 4 and [u.state for u in beat.units] == ["running"]
        assert [g["index"] for g in beat.gpus] == [0, 1]

        # An unreadable plan keeps the last one; a withdrawn plan (node removed) drains every unit.
        redis.values[f"compute:plan:{NODE}"] = "{oops"
        await agent.step()
        assert launcher.stopped == []
        await channel.withdraw(NODE)
        await agent.step()
        assert launcher.stopped == [(f"{NODE}/w0", True)]

    asyncio.run(scenario())


def test_two_units_on_one_host_are_one_machine_with_two_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    beats: list[WorkerHeartbeat] = []

    class Store:
        consumer_group = "shared-memory-workers"
        streams: ClassVar[list[str]] = []

        def use_unit_stream(self, unit_id: str) -> None:
            self.streams.append(unit_id)

        async def write_heartbeat(self, heartbeat: WorkerHeartbeat) -> None:
            beats.append(heartbeat)
            worker._running = False  # one beat is enough

        async def list_worker_heartbeats(self) -> list[WorkerHeartbeat]:
            return beats

        async def machine_names(self) -> dict[str, str]:
            return {}

    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    monkeypatch.setattr("backend.core.pipeline.compute.hardware.snapshot", lambda _fallback=True: {})
    for unit in (ComputeUnit.make(NODE, "w0", gpus=[0]), ComputeUnit.make(NODE, "w1", gpus=[1])):
        argv = worker_command(unit, "py")
        flag = {argv[i]: argv[i + 1] for i in range(4, len(argv), 2)}
        worker = SharedMemoryWorker(
            store=Store(),  # type: ignore[arg-type]
            worker_id=flag["--worker-id"],
            machine_id=flag["--machine-id"],
            pools=flag["--pools"].split(","),
            gpus=[int(flag["--gpus"])],
            unit_id=flag["--unit-id"],
            heartbeat_interval_seconds=0,
        )
        worker._running = True
        asyncio.run(worker._heartbeat_loop())

    assert [b.metadata["unit_id"] for b in beats] == [f"{NODE}/w0", f"{NODE}/w1"]
    assert Store.streams == [f"{NODE}/w0", f"{NODE}/w1"]  # each unit's worker reads its own stream
    assert beats[1].metadata["pinned_gpus"] == [1] and beats[1].metadata["pools"] == ["gpu"]
    orchestrator = SimpleNamespace(node_dispatcher=SimpleNamespace(store=Store()), active_executions={})
    (machine,) = asyncio.run(service.machines(orchestrator))
    assert machine["id"] == NODE and machine["worker_count"] == 2 and machine["status"] == "online"
    assert all(b.last_seen <= datetime.now(UTC) for b in beats)


# -- the process launcher, with real processes ---------------------------------------------------------------------


def _sleeper(tag: str) -> list[str]:
    # Exits 0 on SIGTERM (a drained worker), like the pipeline worker; the unit id is on its command line.
    code = "import signal,sys,time; signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); time.sleep(60)"
    return [sys.executable, "-c", code, "--unit-id", tag]


def _wait_for_exit(launcher: ProcessLauncher, handle: Handle) -> int:
    deadline = time.monotonic() + 10
    while (code := launcher.status(handle)) is None:
        assert time.monotonic() < deadline, "the process did not exit"
        time.sleep(0.05)
    return code


def test_the_process_launcher_runs_each_unit_in_its_own_session(tmp_path: Path) -> None:
    launcher = ProcessLauncher(state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    unit = ComputeUnit.make(NODE, "w0")
    handle = launcher.start(unit, _sleeper(unit.id), {"PATH": "/usr/bin:/bin"})
    try:
        assert os.getpgid(handle.pid) == handle.pid != os.getpgid(0)  # own process group
        assert launcher.status(handle) is None
        assert (tmp_path / "logs" / "lab-box-1__w0.log").exists()

        # A new agent finds the worker through its state file and adopts it.
        (adopted, as_unit), = ProcessLauncher(state_dir=tmp_path / "state", log_dir=tmp_path / "logs").adopt_all(NODE)  # fmt: skip
        assert adopted.pid == handle.pid and adopted.adopted and as_unit == unit
        assert ProcessLauncher(state_dir=tmp_path / "state").adopt_all("other-node") == []

        time.sleep(0.3)  # let the child install its SIGTERM handler
        launcher.stop(handle, graceful=True)
        assert _wait_for_exit(launcher, handle) == 0
    finally:
        if launcher.status(handle) is None:
            launcher.stop(handle, graceful=False)
    launcher.forget(handle)
    assert not (tmp_path / "state" / "lab-box-1__w0.json").exists()


def test_a_hard_stop_kills_the_process_group_and_stale_state_is_not_adopted(tmp_path: Path) -> None:
    launcher = ProcessLauncher(state_dir=tmp_path / "state", log_dir=tmp_path / "logs")
    unit = ComputeUnit.make(NODE, "w1")
    handle = launcher.start(unit, _sleeper(unit.id), {"PATH": "/usr/bin:/bin"})
    launcher.stop(handle, graceful=False)
    assert _wait_for_exit(launcher, handle) == -signal.SIGKILL
    launcher.stop(handle, graceful=True)  # already gone: no error

    # The state file of a worker that is gone (or whose pid now runs something else) is dropped, not adopted.
    assert launcher.adopt_all(NODE) == []
    assert not (tmp_path / "state" / "lab-box-1__w1.json").exists()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / "state" / "lab-box-1__w1.json").write_text(
            f'{{"pid": {other.pid}, "unit": {unit.model_dump_json()}}}', encoding="utf-8"
        )
        assert launcher.adopt_all(NODE) == []
    finally:
        other.kill()
        other.wait()
    gone = Handle(unit.id, other.pid, adopted=True)
    assert launcher.status(gone) == EXIT_CODE_UNKNOWN


def test_restart_clears_a_crash_loop_and_restarts_a_running_worker_without_counting_a_crash() -> None:
    launcher, clock = FakeLauncher(), Clock()
    agent = _agent(launcher, clock)
    w0 = ComputeUnit.make(NODE, "w0", gpus=[0])
    plan = _plan(w0)
    agent.reconcile(plan)
    for _ in range(CRASH_LOOP_LIMIT):
        launcher.exit(agent, w0.id, code=3)
        agent.reconcile(plan)
        clock.now += 61
        agent.reconcile(plan)
    assert agent.units[w0.id].state == UnitState.CRASH_LOOP

    agent.apply_actions({w0.id: "restart"})
    agent.reconcile(plan)
    entry = agent.units[w0.id]
    assert entry.state == UnitState.RUNNING and not entry.crashes

    agent.apply_actions({w0.id: "restart"})  # running: killed, then started again, not a crash
    assert launcher.stopped[-1] == (w0.id, False)
    launcher.exit(agent, w0.id, code=-9)
    agent.reconcile(plan)
    assert entry.state == UnitState.RUNNING and not entry.crashes
    agent.apply_actions({w0.id: "stop_now", "x/y": "explode"})
    assert launcher.stopped[-1] == (w0.id, False)


def test_stop_units_drains_the_workers_an_earlier_agent_left_running() -> None:
    from backend.core.pipeline.compute.agent.agent import stop_units

    launcher = FakeLauncher()
    w0, w1 = ComputeUnit.make(NODE, "w0"), ComputeUnit.make(NODE, "w1")
    launcher.adoptable = [(Handle(w0.id, 41, adopted=True), w0), (Handle(w1.id, 42, adopted=True), w1)]
    assert stop_units(NODE, launcher) == 2
    assert launcher.stopped == [(w0.id, True), (w1.id, True)]
