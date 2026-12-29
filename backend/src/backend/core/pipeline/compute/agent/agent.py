"""The node agent's reconcile loop (D23 §5.1, §5.3, §9.1).

Every ``RECONCILE_SECONDS`` the agent reads its node's plan, compares it with the workers it runs, and acts:

| Situation | Action |
|---|---|
| A running unit with no worker | start it (``CUDA_VISIBLE_DEVICES``, worker id = unit id, machine id = node id, pools) |
| A worker whose unit was removed or set to ``stopped`` | drain it: SIGTERM, it finishes its step and exits |
| A unit whose GPUs, pools or limits changed, or the node's runtime | drain the old worker, then start the new one |
| A worker that died on its own | restart it after a backoff (2 s, doubling, at most 60 s) |
| ``CRASH_LOOP_LIMIT`` deaths within ``CRASH_LOOP_WINDOW_SECONDS`` | stop restarting: the unit shows ``crash_loop`` until its spec changes |

Without a plan (the API has not published one yet) the agent runs ``fallback_units``: one worker with every GPU, as a
plain ``pipeline-worker`` would, or the auto layout (one per GPU plus a CPU unit) with ``--layout auto``. A plan that
disappears after one was read (the node was removed) drains every unit. When the agent stops, its workers keep running
(they are in their own sessions); the next agent adopts them.

Runtimes (§7): ``run_agent`` gives the agent the ``process`` and ``docker`` launchers; each plan's node runtime picks
one (``auto``: ``docker`` when the plan needs hard limits and Docker with the NVIDIA toolkit is set up, else
``process``), a unit may name its own, and each worker remembers the launcher that started it. A unit's environment
(§10.3) picks the Python of a process worker (``COMPUTE_ENVIRONMENT_PYTHONS``) or the image of a container.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import cast

from backend.core.pipeline.compute.agent.launchers import CONTAINER_RUNTIMES, LAUNCHERS, missing_runtime
from backend.core.pipeline.compute.agent.launchers.base import Handle, Launcher, LauncherUnavailableError
from backend.core.pipeline.compute.environments import python_for
from backend.core.pipeline.compute.log_tail import MAX_TAIL_LINES, Tail
from backend.core.pipeline.compute.nodes import KNOWN_POOLS, ComputeUnit, GpuInfo, Node, NodeKind, Runtime, auto_layout
from backend.core.pipeline.compute.plan import (
    AgentHeartbeat,
    AsyncKeyValue,
    LogRequest,
    NodePlan,
    PlanChannel,
    PlanFormatError,
    UnitReport,
    WorkerLog,
)
from backend.core.pipeline.compute.reachability import ReachabilityCheck, node_checks
from backend.core.platform.backends import load_plugins
from backend.core.platform.logging_config import redact_known

logger = logging.getLogger(__name__)

RUNNER_MODULE = "backend.core.pipeline.engine.orchestration.runner"
GPU_MEMORY_FRACTION_ENV = "MW_GPU_MEMORY_FRACTION"  # read by the runner (runner.GPU_MEMORY_FRACTION_ENV)
RECONCILE_SECONDS = 5.0
GPU_READ_SECONDS = 30.0
RESTART_BACKOFF_SECONDS = 2.0
RESTART_BACKOFF_MAX_SECONDS = 60.0
CRASH_LOOP_LIMIT = 5
CRASH_LOOP_WINDOW_SECONDS = 600.0
LAYOUTS = ("single", "auto")


class UnitState(StrEnum):
    RUNNING = "running"
    DRAINING = "draining"
    BACKOFF = "backoff"  # died; restarts at next_start_at
    CRASH_LOOP = "crash_loop"
    STOPPED = "stopped"
    FAILED = "failed"  # cannot be started (runtime not available)


@dataclass
class _Unit:
    unit: ComputeUnit
    state: UnitState = UnitState.STOPPED
    handle: Handle | None = None
    restarts: int = 0
    crashes: deque[float] = field(default_factory=deque)
    next_start_at: float = 0.0
    last_exit_code: int | None = None
    message: str = ""
    replacement: ComputeUnit | None = None  # started once the draining worker has exited
    restarting: bool = False  # killed on request: its exit is not a crash
    launcher_id: str = ""  # the runtime that started (or last tried to start) its worker

    def report(self) -> UnitReport:
        return UnitReport(
            unit_id=self.unit.id,
            state=self.state.value,
            pid=self.handle.pid if self.handle else None,
            restarts=self.restarts,
            last_exit_code=self.last_exit_code,
            message=self.message,
        )


def fallback_units(node_id: str, gpus: list[int], layout: str = "single") -> list[ComputeUnit]:
    """The units to run while the node has no published plan. ``single``: one worker with every GPU that takes every
    pool (what ``pipeline-worker`` alone does); ``auto``: the auto layout."""
    if layout == "auto":
        return auto_layout(Node(id=node_id, gpus=[GpuInfo(index=index) for index in gpus]))
    return [ComputeUnit.make(node_id, "w0", gpus=sorted(gpus), pools=list(KNOWN_POOLS))]


def worker_command(unit: ComputeUnit, python: str = sys.executable) -> list[str]:
    command = [python, "-m", RUNNER_MODULE, "pipeline-worker", "--worker-id", unit.id, "--unit-id", unit.id]
    command += ["--machine-id", unit.node_id, "--gpus", ",".join(map(str, unit.gpus)) or "none"]
    return [*command, "--pools", ",".join(unit.default_pools())]


def worker_env(unit: ComputeUnit, base: dict[str, str]) -> dict[str, str]:
    """The worker's environment: the agent's (Redis URL, join token, settings) plus its GPUs, set before any import of
    torch. A CPU unit sees no GPU."""
    env = {**base, "CUDA_VISIBLE_DEVICES": ",".join(map(str, unit.gpus)), "PYTHONUNBUFFERED": "1"}
    env.pop(GPU_MEMORY_FRACTION_ENV, None)
    if unit.gpu_memory_fraction is not None and unit.gpus:
        env[GPU_MEMORY_FRACTION_ENV] = str(unit.gpu_memory_fraction)
    return env


class NodeAgent:
    """Runs the units of one node. ``reconcile`` is synchronous and takes the plan, so tests drive it with a fake
    launcher and clock; ``run`` is the loop around it."""

    def __init__(
        self,
        node_id: str,
        launcher: Launcher,
        channel: PlanChannel | None = None,
        clock: Callable[[], float] = time.monotonic,
        python: str = sys.executable,
        base_env: dict[str, str] | None = None,
        read_gpus: Callable[[], list[GpuInfo]] | None = None,
        layout: str = "single",
        launchers: dict[str, Launcher] | None = None,
    ) -> None:
        """``launcher`` alone: every unit runs in it. ``launchers`` (by runtime id): each plan's runtime picks one
        (§7.4); ``launcher`` is then the one for units without a plan."""
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
        self.node_id = node_id
        self.launcher = launcher
        self.launchers = dict(launchers) if launchers else {launcher.id: launcher}
        self.fixed = launchers is None
        self.runtime = launcher.id  # what the node's runtime resolved to for the current plan
        self._resolved: tuple[int, str] | None = None  # (plan version, runtime): auto is resolved once per plan
        self.channel = channel
        self.clock = clock
        self.python = python
        self.base_env = dict(os.environ if base_env is None else base_env)
        self.read_gpus = read_gpus or detect_gpus
        self.layout = layout
        self.units: dict[str, _Unit] = {}
        self.applied_version: int | None = None
        self.plan: NodePlan | None = None  # the last plan read
        self.gpus: list[GpuInfo] = []
        self.checks: list[ReachabilityCheck] = []  # set by run_agent at start (D23 §6.5)
        self.checked_at: datetime | None = None
        self._gpus_read_at: float | None = None

    # -- reconcile -------------------------------------------------------------------------------------------------

    def adopt(self) -> None:
        """Take over the workers an earlier agent of this node started and that still run."""
        for launcher in self.launchers.values():
            for handle, unit in launcher.adopt_all(self.node_id):
                self.units[unit.id] = _Unit(unit=unit, state=UnitState.RUNNING, handle=handle, launcher_id=launcher.id)

    # -- runtimes (§7.4) ---------------------------------------------------------------------------------------------

    def _node_runtime(self, plan: NodePlan | None) -> str:
        """The runtime the node's units run in: the plan's, with ``auto`` resolved once per plan version."""
        if self.fixed or plan is None:
            return self.launcher.id
        if self._resolved is not None and self._resolved[0] == plan.version:
            return self._resolved[1]
        from backend.core.pipeline.compute.agent.launchers import resolve_runtime

        docker = self.launchers.get(Runtime.DOCKER.value)
        ready = bool(docker is not None and docker.availability().available)
        gpus = bool(ready and getattr(docker, "gpus_supported", lambda: False)())
        kubernetes = plan.node.kind == NodeKind.KUBERNETES
        runtime = resolve_runtime(
            plan.node.runtime, plan.units, docker_ready=ready, docker_gpus=gpus, kubernetes_node=kubernetes
        ).value
        if runtime != self.runtime:
            logger.info("Node %s runs its units with the %s runtime (configured: %s)", self.node_id, runtime,
                        plan.node.runtime.value)
        self._resolved = (plan.version, runtime)
        return runtime

    def _runtime_of(self, unit: ComputeUnit) -> str:
        if self.fixed or unit.runtime in (None, Runtime.AUTO):
            return self.runtime
        return unit.runtime.value

    def _launcher_of(self, entry: _Unit) -> Launcher:
        return self.launchers.get(entry.launcher_id) or self.launcher

    def desired_units(self, plan: NodePlan | None) -> list[ComputeUnit]:
        if plan is None:
            return fallback_units(self.node_id, [gpu.index for gpu in self.gpus], self.layout)
        return [unit for unit in plan.units if unit.desired == "running"]

    def reconcile(self, plan: NodePlan | None) -> None:
        now = self.clock()
        self._collect_exits(now)
        self.runtime = self._node_runtime(plan)
        wanted = {unit.id: unit for unit in self.desired_units(plan)}
        for unit_id, current in list(self.units.items()):
            if unit_id not in wanted:
                self._retire(unit_id, current)
        for unit_id, unit in wanted.items():
            entry = self.units.get(unit_id)
            if entry is None:
                entry = self.units[unit_id] = _Unit(unit=unit)
                self._start(entry, now)
            elif unit != entry.unit or (entry.launcher_id and entry.launcher_id != self._runtime_of(unit)):
                self._replace(entry, unit, now)  # changed settings, or the node's runtime changed
            elif entry.state in {UnitState.STOPPED, UnitState.FAILED} or (
                entry.state == UnitState.BACKOFF and now >= entry.next_start_at
            ):
                self._start(entry, now)
        if plan is not None:
            self.applied_version = plan.version

    def _collect_exits(self, now: float) -> None:
        for unit_id, entry in list(self.units.items()):
            if entry.handle is None:
                continue
            launcher = self._launcher_of(entry)
            code = launcher.status(entry.handle)
            if code is None:
                continue
            launcher.forget(entry.handle)
            entry.handle = None
            entry.last_exit_code = code
            if entry.restarting:
                entry.restarting = False
                entry.state = UnitState.STOPPED  # started again below
                entry.message = ""
                continue
            if entry.state == UnitState.DRAINING:
                if entry.replacement is not None:
                    entry.unit, entry.replacement = entry.replacement, None
                    entry.crashes.clear()
                    entry.state = UnitState.STOPPED  # started again below with the new spec
                    entry.message = ""
                else:
                    del self.units[unit_id]
                    logger.info("Unit %s drained and stopped", unit_id)
                continue
            self._crashed(entry, code, now)

    def _crashed(self, entry: _Unit, code: int, now: float) -> None:
        entry.crashes.append(now)
        while entry.crashes and now - entry.crashes[0] > CRASH_LOOP_WINDOW_SECONDS:
            entry.crashes.popleft()
        if len(entry.crashes) >= CRASH_LOOP_LIMIT:
            entry.state = UnitState.CRASH_LOOP
            entry.message = (
                f"exited {len(entry.crashes)} times in {CRASH_LOOP_WINDOW_SECONDS:.0f} s (last exit code {code}); "
                "not restarted until its settings change"
            )
            logger.error("Unit %s is crash-looping: %s", entry.unit.id, entry.message)
            return
        delay = min(RESTART_BACKOFF_SECONDS * 2 ** (len(entry.crashes) - 1), RESTART_BACKOFF_MAX_SECONDS)
        entry.state = UnitState.BACKOFF
        entry.next_start_at = now + delay
        entry.message = f"exited with code {code}; restarting in {delay:.0f} s"
        logger.warning("Unit %s %s", entry.unit.id, entry.message)

    def _retire(self, unit_id: str, entry: _Unit) -> None:
        """The unit is no longer wanted: drain its worker, or forget it if none runs."""
        entry.replacement = None
        if entry.handle is None:
            del self.units[unit_id]
        elif entry.state != UnitState.DRAINING:
            self._drain(entry)

    def _replace(self, entry: _Unit, unit: ComputeUnit, now: float) -> None:
        """The unit's settings changed: drain the old worker first (§5.3), or start the new spec at once."""
        if entry.handle is None:
            entry.unit = unit
            entry.crashes.clear()
            entry.message = ""
            self._start(entry, now)
            return
        entry.replacement = unit
        if entry.state != UnitState.DRAINING:
            self._drain(entry)

    def _drain(self, entry: _Unit) -> None:
        if entry.handle is None:
            return
        logger.info("Draining unit %s (pid %s)", entry.unit.id, entry.handle.pid)
        self._launcher_of(entry).stop(entry.handle, graceful=True)
        entry.state = UnitState.DRAINING
        entry.message = "finishing its step, then stopping"

    def _start(self, entry: _Unit, now: float) -> None:
        unit = entry.unit
        runtime = self._runtime_of(unit)
        entry.launcher_id = runtime
        try:
            launcher = self.launchers.get(runtime)
            if launcher is None:
                raise LauncherUnavailableError(missing_runtime(runtime))
            available = launcher.availability()
            if not available.available:
                raise LauncherUnavailableError(f"the {runtime} runtime is not set up: {available.reason}")
            # A container brings its own Python; a process needs the environment's interpreter on this node.
            python = self.python if runtime in CONTAINER_RUNTIMES else python_for(unit.environment, self.python)
            if python is None:
                raise LauncherUnavailableError(
                    f"environment {unit.environment!r} has no interpreter on this node (COMPUTE_ENVIRONMENT_PYTHONS)"
                )
            entry.handle = launcher.start(unit, worker_command(unit, python), worker_env(unit, self.base_env))
        except LauncherUnavailableError as exc:
            entry.state = UnitState.FAILED
            entry.message = str(exc)
            return
        except OSError as exc:
            logger.warning("Could not start unit %s: %s", unit.id, exc)
            self._crashed(entry, -1, now)
            entry.message = f"could not start: {exc}"
            return
        if entry.state == UnitState.BACKOFF:
            entry.restarts += 1
        entry.state = UnitState.RUNNING
        entry.message = ""

    def stop_now(self, unit_id: str) -> bool:
        """Kill a unit's worker at once ("stop now", §5.3): its step is queued again by lease recovery. A unit the
        plan still wants is started again (as after a crash); stop it in the plan first to keep it stopped."""
        entry = self.units.get(unit_id)
        if entry is None or entry.handle is None:
            return False
        self._launcher_of(entry).stop(entry.handle, graceful=False)
        return True

    def restart(self, unit_id: str) -> bool:
        """Start the unit's worker afresh ("Restart"): kill the running one, or clear a crash loop or a failure, and
        start it at the next reconcile. Its crash history is cleared."""
        entry = self.units.get(unit_id)
        if entry is None:
            return False
        entry.crashes.clear()
        entry.next_start_at = 0.0
        if entry.handle is not None:
            entry.restarting = True
            self._launcher_of(entry).stop(entry.handle, graceful=False)
        elif entry.state in {UnitState.CRASH_LOOP, UnitState.FAILED, UnitState.BACKOFF}:
            entry.state = UnitState.STOPPED
            entry.message = ""
        return True

    def apply_actions(self, actions: dict[str, str]) -> None:
        """Unit actions the API asked for (``plan.UNIT_ACTIONS``), by unit id."""
        for unit_id, action in actions.items():
            done = (
                self.restart(unit_id)
                if action == "restart"
                else self.stop_now(unit_id)
                if action == "stop_now"
                else None
            )
            if done is None:
                logger.warning("Ignoring unknown action %r for unit %s", action, unit_id)
            elif not done:
                logger.info("Action %s for unit %s: the unit does not run here", action, unit_id)

    def read_log(self, unit_id: str, request: LogRequest) -> WorkerLog:
        """The end of a unit's log from its launcher (a unit that stopped keeps its log), redacted here: the text leaves
        the machine (D28 phase 3)."""
        entry = self.units.get(unit_id)
        launchers = [self._launcher_of(entry)] if entry else list(self.launchers.values())
        lines = min(request.lines, MAX_TAIL_LINES)
        readers = [reader for launcher in launchers if (reader := getattr(launcher, "tail", None)) is not None]
        if not readers:
            runtime = entry.launcher_id if entry else self.runtime
            detail = f"the {runtime} runtime does not offer its workers' logs to the agent"
            return WorkerLog(request_id=request.request_id, unit_id=unit_id, available=False, detail=detail)
        for reader in readers:
            try:
                found: Tail = reader(unit_id, lines)
            except FileNotFoundError:
                continue
            except (OSError, LauncherUnavailableError) as exc:
                detail = f"could not read the log: {exc}"
                return WorkerLog(request_id=request.request_id, unit_id=unit_id, available=False, detail=detail)
            return WorkerLog(
                request_id=request.request_id,
                unit_id=unit_id,
                available=True,
                text=redact_known(found.text),
                truncated=found.truncated,
                size_bytes=found.size_bytes,
            )
        detail = "this machine keeps no log of that worker"
        return WorkerLog(request_id=request.request_id, unit_id=unit_id, available=False, detail=detail)

    async def answer_log_requests(self, requests: dict[str, LogRequest]) -> None:
        if self.channel is None:
            return
        for unit_id, request in requests.items():
            await self.channel.answer_log(await asyncio.to_thread(self.read_log, unit_id, request))

    # -- loop ------------------------------------------------------------------------------------------------------

    def heartbeat(self) -> AgentHeartbeat:
        return AgentHeartbeat(
            node_id=self.node_id,
            applied_version=self.applied_version,
            runtime=self.runtime,
            gpus=[gpu.model_dump() for gpu in self.gpus],
            units=[entry.report() for entry in self.units.values()],
            checks=self.checks,
            checked_at=self.checked_at,
        )

    def refresh_gpus(self) -> None:
        now = self.clock()
        if self._gpus_read_at is not None and now - self._gpus_read_at < GPU_READ_SECONDS:
            return
        self._gpus_read_at = now
        try:
            self.gpus = self.read_gpus()
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not read this node's GPUs: %s", exc)

    async def step(self) -> None:
        """One pass: read the plan, reconcile, report. An unreadable plan counts as the last one that was read."""
        if self.channel is None:
            raise RuntimeError("the agent has no plan channel")
        await asyncio.to_thread(self.refresh_gpus)
        try:
            plan = await self.channel.read(self.node_id)
        except PlanFormatError as exc:
            logger.error("%s; keeping the last plan", exc)
            plan = self.plan
        self.apply_actions(await self.channel.take_actions(self.node_id))
        await self.answer_log_requests(await self.channel.take_log_requests(self.node_id))
        if plan is None and self.plan is not None:
            # The plan was withdrawn (the node was removed): drain every unit instead of falling back.
            plan = NodePlan(version=self.plan.version, node=self.plan.node, units=[])
        self.reconcile(plan)
        if plan is not None:
            self.plan = plan
            await self.channel.ack(self.node_id, plan.version)
        await self.channel.beat(self.heartbeat())

    async def run(self, stop: asyncio.Event | None = None, interval: float = RECONCILE_SECONDS) -> None:
        stop = stop or asyncio.Event()
        await asyncio.to_thread(self.refresh_gpus)
        self.adopt()
        while not stop.is_set():
            try:
                await self.step()
            except (OSError, ConnectionError) as exc:  # Redis away: the workers keep running; try again
                logger.warning("Node agent %s could not reach the plan store: %s", self.node_id, exc)
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except TimeoutError:
                continue


def detect_gpus() -> list[GpuInfo]:
    from backend.core.pipeline.execution.gpus import gpu_devices

    return [
        GpuInfo(index=gpu.index, name=gpu.name, memory_gb=gpu.memory_total_gb)
        for gpu in gpu_devices(torch_fallback=False)
    ]


def stop_units(node_id: str | None = None, launcher: Launcher | None = None) -> int:
    """Drain every worker an agent of ``node_id`` started that still runs (``runner node-agent --stop-units``):
    the way to stop a node's units once its agent is stopped. Returns how many were asked to stop."""
    if launcher is None:
        load_plugins()  # their runtimes have workers to stop too
    launchers: list[Launcher] = [launcher] if launcher else [make() for make in LAUNCHERS.values()]
    stopped = 0
    for each in launchers:
        found = each.adopt_all(node_id or socket.gethostname())
        for handle, _unit in found:
            each.stop(handle, graceful=True)
        stopped += len(found)
    return stopped


async def run_agent(node_id: str | None = None, layout: str = "single") -> None:
    """``runner.py node-agent``: run this node's agent against the platform's Redis until interrupted."""
    import signal

    from redis.asyncio import Redis

    from backend.core.pipeline.compute.agent.launchers import ProcessLauncher
    from backend.core.platform.config import settings
    from backend.core.platform.storage.artifact_store import get_artifact_store

    redis = Redis.from_url(settings.REDIS_URL, decode_responses=True)
    channel = PlanChannel(cast("AsyncKeyValue", redis))
    process = ProcessLauncher()
    load_plugins()  # before the agent adopts what runs: a plugin's runtime (kubernetes) may hold some of it
    launchers: dict[str, Launcher] = {**{name: make() for name, make in LAUNCHERS.items()}, process.id: process}
    agent = NodeAgent(node_id or socket.gethostname(), process, channel, layout=layout, launchers=launchers)
    agent.checks = await node_checks(settings.REDIS_URL, get_artifact_store(), Path(settings.RUNTIME_PATH) / "temp")
    agent.checked_at = datetime.now(UTC)
    for check in agent.checks:
        (logger.info if check.ok else logger.warning)("Reachability %s: %s", check.name, check.detail)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(signum, stop.set)
        except (NotImplementedError, RuntimeError):
            logger.debug("No handler for signal %s here", signum)
    logger.info("Node agent %s started (layout without a plan: %s)", agent.node_id, layout)
    try:
        await agent.run(stop)
    finally:
        await redis.aclose()
        logger.info("Node agent %s stopped; its workers keep running", agent.node_id)
