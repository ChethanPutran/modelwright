"""Placing pipeline steps on compute units (D23 §8): what a step needs, and which unit runs it.

**Requirements (§8.1).** A step's pool comes from its job type (``JOB_POOLS``: model work → ``gpu``, data work → ``cpu``,
deployment → ``deploy``) unless its settings name one (``compute_pool``); it may also ask for a number of GPUs
(``compute_gpus``, or the ``gpu`` resource), a node it must run on (``compute_node``) and a preferred node.

**Placement (§8.2, §8.3).** The Placer looks at the units that report (worker heartbeats with a ``unit_id``, from
node agents) and the units in stored plans:

- a free unit that fits takes the step: its pool, enough GPUs, enough memory, the right node; best fit first (the
  step's own pool, the preferred node, the fewest spare GPUs);
- a ``cpu`` step may take an idle ``gpu`` unit when ``COMPUTE_IDLE_GPU_TAKES_CPU`` is on and no GPU step waits;
- a pool no unit has falls back (``gpu`` and ``deploy`` steps to ``cpu`` units) unless the step named its pool;
- if fitting units exist but are busy or not running, the step **waits** with a reason;
- if no unit could ever fit, the step is **refused** with the reason, unless workers without an agent are online
  (they read the shared stream, as before D23), or no unit exists at all (then the shared stream as before).

**Projects in parallel (§8.6, phase 3).** A unit may be reserved for some projects (``project_ids``; empty = any):
other projects' steps never run there, and a project's steps prefer its own units. When several steps wait for the
same units, the one whose project used the least compute in the last ``COMPUTE_FAIR_SHARE_HOURS`` goes first (a unit
hour counts as many hours as the unit has GPUs, at least one; running steps count as they go), then the more urgent
priority, then the older; 0 hours turns the usage ordering off. Usage is counted in this process from the steps it
placed, so it starts again from zero when the API restarts.

The Placer keeps its own claims (one step per unit), so a unit is not given two steps between heartbeats. It runs in
the API process (one API instance; D23 P5).
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from backend.common.enums import NodeType
from backend.core.pipeline.compute.nodes import BASE_ENVIRONMENT

GPU_POOL, CPU_POOL, DEPLOY_POOL = "gpu", "cpu", "deploy"
POOL_OPTIONS = ("auto", GPU_POOL, CPU_POOL, DEPLOY_POOL)

# The pool of each job type (§8.2); a type not listed is a CPU step.
JOB_POOLS: dict[str, str] = {
    NodeType.MODEL_TRAINING.value: GPU_POOL,
    NodeType.MODEL_FINETUNING.value: GPU_POOL,
    NodeType.MODEL_EVALUATION.value: GPU_POOL,
    NodeType.OPTIMIZATION.value: GPU_POOL,
    NodeType.BATCH_INFERENCE.value: GPU_POOL,
    NodeType.MODEL_GRAPH.value: GPU_POOL,
    NodeType.LABELING_SUGGESTIONS.value: GPU_POOL,
    NodeType.MODEL_DEPLOYMENT.value: DEPLOY_POOL,
}
# Where a step goes when no unit has its pool (and the step did not name the pool itself).
POOL_FALLBACK: dict[str, str] = {GPU_POOL: CPU_POOL, DEPLOY_POOL: CPU_POOL}

# The step settings that carry its requirements (stage catalog advanced fields, node metadata "compute").
COMPUTE_SETTING_KEYS = ("compute_pool", "compute_gpus", "compute_node")
# Set by the controller from the step's engine (compute/environments.py), not by the user.
ENVIRONMENT_KEY = "compute_environment"
# Set by the controller from a distributed training step's ``num_nodes`` (gang, §8.4).
NODES_KEY = "compute_nodes"
# A unit not heard from for this long is not running (as the Compute screen's "lost").
UNIT_HEARTBEAT_LOST_SECONDS = 60.0
UNIT_GONE_SECONDS = 600.0  # longer than any restart: the machine has left
MAX_NAMED_UNITS = 3  # units a waiting step names as not running
DEFAULT_PRIORITY = 2  # JobPriority.NORMAL; lower numbers are more urgent (as in quotas.py)
# A running step counts at least this long, so a project that just started a step goes after one that has none.
MIN_RUNNING_SECONDS = 1.0
# A multi-node step that has waited this long holds the free units it fits, so small steps cannot starve it (§8.4).
GANG_AGING_SECONDS = 300.0


class PlacementError(RuntimeError):
    """No unit could ever run the step (the message says why)."""


@dataclass(frozen=True)
class StepRequirements:
    pool: str = CPU_POOL
    pool_named: bool = False  # the step chose its pool; no fallback to another pool
    gpus: int = 0
    memory_gb: float | None = None
    require_node: str | None = None
    prefer_node: str | None = None
    project_id: str | None = None  # whose step it is: unit reservations and fair share (§8.6)
    priority: int = DEFAULT_PRIORITY
    environment: str = BASE_ENVIRONMENT  # the engine environment the step needs (§10.3)
    nodes: int = 1  # units on this many different nodes, all at once (gang, §8.4)
    deploys: bool = False  # only a worker that can build and run model images (ISS-0738)

    def describe(self) -> str:
        parts = [f"pool {self.pool}"]
        if self.gpus:
            parts.append(f"{self.gpus} GPU{'s' if self.gpus > 1 else ''}")
        if self.memory_gb:
            parts.append(f"{self.memory_gb:g} GB")
        if self.require_node:
            parts.append(f"node {self.require_node}")
        if self.environment != BASE_ENVIRONMENT:
            parts.append(f"environment {self.environment}")
        if self.nodes > 1:
            parts.append(f"{self.nodes} nodes")
        return ", ".join(parts)


def compute_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    """The compute requirements set on a step (``compute_pool``, ``compute_gpus``, ``compute_node``), blanks dropped."""
    found: dict[str, Any] = {}
    for key in COMPUTE_SETTING_KEYS:
        value = (settings or {}).get(key)
        if value in (None, "", "auto"):
            continue
        found[key] = value.strip() if isinstance(value, str) else value
    return found


def step_requirements(
    node_type: str, compute: dict[str, Any] | None = None, resources: dict[str, Any] | None = None
) -> StepRequirements:
    """What a step of ``node_type`` needs, from its compute settings and its node resources (``gpu`` is read as the
    GPU count, as the Ray dispatcher does; ``memory_gb`` as its memory). Raises ValueError for a bad value."""
    compute = compute or {}
    resources = resources or {}
    pool = str(compute.get("compute_pool") or "").lower()
    if pool and pool not in POOL_OPTIONS:
        raise ValueError(f"compute_pool must be one of {', '.join(POOL_OPTIONS)}, not {pool!r}")
    named = bool(pool) and pool != "auto"
    gpus_value = compute.get("compute_gpus", resources.get("gpus", resources.get("gpu", 0)))
    try:
        gpus = int(float(gpus_value or 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"compute_gpus must be a whole number, not {gpus_value!r}") from exc
    if gpus < 0:
        raise ValueError("compute_gpus cannot be negative")
    memory = resources.get("memory_gb")
    nodes_value = compute.get(NODES_KEY, resources.get("nodes", 1))
    try:
        nodes = max(int(float(nodes_value or 1)), 1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"the number of nodes must be a whole number, not {nodes_value!r}") from exc
    node = compute.get("compute_node") or resources.get("require_node")
    return StepRequirements(
        pool=pool if named else (GPU_POOL if gpus else JOB_POOLS.get(node_type, CPU_POOL)),
        pool_named=named,
        gpus=gpus,
        memory_gb=float(memory) if memory else None,
        require_node=str(node) if node else None,
        environment=str(compute.get(ENVIRONMENT_KEY) or resources.get("environment") or BASE_ENVIRONMENT),
        nodes=nodes,
        deploys=node_type == NodeType.MODEL_DEPLOYMENT.value,
        prefer_node=str(resources["prefer_node"]) if resources.get("prefer_node") else None,
    )


@dataclass
class UnitView:
    """A unit as the Placer sees it: from its worker's heartbeat, or only from a stored plan (``online`` False)."""

    unit_id: str
    node_id: str
    pools: list[str]
    gpus: int
    memory_gb: float | None = None
    online: bool = True
    busy: bool = False
    project_ids: list[str] = field(default_factory=list)  # reserved for these projects; empty = any (§8.6)
    environment: str = BASE_ENVIRONMENT
    planned: bool = False  # part of a stored plan, so its node agent is expected to run it
    gone: bool = False  # silent for longer than a restart takes
    deploys: bool = True  # as its worker reports; not known for a unit that is only planned


@dataclass
class Decision:
    """``unit_id`` to send to it (``unit_ids``: one per node of a gang, rank 0 first); ``shared`` for the shared
    stream; else ``wait`` with ``reason``."""

    unit_id: str | None = None
    unit_ids: list[str] = field(default_factory=list)
    shared: bool = False
    wait: bool = False
    reason: str = ""


def units_from_heartbeats(
    heartbeats: list[Any], now: float | None = None, deploying: bool = False
) -> tuple[list[UnitView], int]:
    """Units reported by node-agent workers, and the number of online workers without a unit (legacy workers);
    ``deploying``: only those of them that can run a deployment."""
    now = time.time() if now is None else now
    units: list[UnitView] = []
    legacy = 0
    for beat in heartbeats:
        meta = beat.metadata or {}
        silent = now - beat.last_seen.timestamp()
        online = silent < UNIT_HEARTBEAT_LOST_SECONDS
        if not meta.get("unit_id"):
            legacy += int(online and (not deploying or meta.get("deploys", True)))
            continue
        pinned = meta.get("pinned_gpus")
        gpus = len(pinned) if isinstance(pinned, list) else len((meta.get("hardware") or {}).get("gpus") or [])
        units.append(
            UnitView(
                unit_id=str(meta["unit_id"]),
                node_id=beat.machine_id,
                pools=list(meta.get("pools") or [CPU_POOL]),
                gpus=gpus,
                online=online,
                gone=silent >= UNIT_GONE_SECONDS,
                busy=beat.active_tasks > 0,
                deploys=bool(meta.get("deploys", True)),
            )
        )
    return units, legacy


def units_from_plans(plans: list[tuple[Any, list[Any]]]) -> list[UnitView]:
    """Units of stored plans (``node_store``) that should be running, as offline views."""
    return [
        UnitView(
            unit_id=unit.id,
            node_id=node.id,
            pools=unit.default_pools(),
            gpus=len(unit.gpus),
            memory_gb=unit.memory_gb,
            online=False,
            project_ids=list(unit.project_ids),
            environment=unit.environment,
            planned=True,
        )
        for node, units in plans
        for unit in units
        if unit.desired == "running"
    ]


@dataclass
class Ticket:
    """A step being placed: what it needs and since when it asks (fair share orders the waiting ones)."""

    task_id: str
    req: StepRequirements
    since: float


@dataclass
class _Running:
    project_id: str | None
    weight: int  # GPUs of the unit, at least 1
    started: float
    priority: int = DEFAULT_PRIORITY
    preempting: bool = False  # asked to checkpoint and give up its unit (``victim``)


@dataclass
class Placer:
    idle_gpu_takes_cpu: bool | None = None  # None: the COMPUTE_IDLE_GPU_TAKES_CPU setting, read at each placement
    fair_share_hours: float | None = None  # None: the COMPUTE_FAIR_SHARE_HOURS setting
    clock: Callable[[], float] = time.time
    claims: dict[str, str] = field(default_factory=dict)  # unit id -> task id
    waiting: Counter[str] = field(default_factory=Counter)  # steps waiting per pool
    tickets: dict[str, Ticket] = field(default_factory=dict)  # task id -> the step being placed
    running: dict[str, _Running] = field(default_factory=dict)  # task id -> what its claim counts for
    usage: dict[str, deque[tuple[float, float]]] = field(default_factory=dict)  # project -> (ended, unit-hours)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # -- tickets and usage (fair share, §8.6) -------------------------------------------------------------------

    def enter(self, task_id: str, req: StepRequirements) -> None:
        """The step starts asking for a unit (kept until ``leave``)."""
        self.tickets.setdefault(task_id, Ticket(task_id, req, self.clock()))

    def leave(self, task_id: str) -> None:
        self.tickets.pop(task_id, None)

    def _window_hours(self) -> float:
        if self.fair_share_hours is not None:
            return self.fair_share_hours
        from backend.core.platform.config import settings

        return float(settings.COMPUTE_FAIR_SHARE_HOURS)

    def recent_usage(self, project_id: str | None, now: float | None = None) -> float:
        """Unit-hours (GPU units count their GPUs) of ``project_id`` in the window, running steps included."""
        now = self.clock() if now is None else now
        start = now - self._window_hours() * 3600
        done = self.usage.get(project_id or "", deque())
        while done and done[0][0] < start:
            done.popleft()
        total = sum(hours for _, hours in done)
        for run in self.running.values():
            if run.project_id == project_id:
                total += max(now - max(run.started, start), MIN_RUNNING_SECONDS) / 3600 * run.weight
        return total

    def _order(self, ticket: Ticket, now: float) -> tuple[int, float, int, float, str]:
        usage = self.recent_usage(ticket.req.project_id, now) if self._window_hours() > 0 else 0.0
        aged = ticket.req.nodes > 1 and now - ticket.since >= GANG_AGING_SECONDS
        return (0 if aged else 1, usage, ticket.req.priority, ticket.since, ticket.task_id)

    def _known(self, live: list[UnitView], planned: list[UnitView] | None) -> list[UnitView]:
        by_id = {unit.unit_id: unit for unit in planned or []}
        for unit in live:  # a live unit keeps the limits and reservations of its plan
            plan = by_id.pop(unit.unit_id, None)
            if plan is not None:
                unit.memory_gb = unit.memory_gb if unit.memory_gb is not None else plan.memory_gb
                unit.project_ids = unit.project_ids or plan.project_ids
                unit.environment = plan.environment
                unit.planned = True
        return [*live, *by_id.values()]

    def _gang(self, req: StepRequirements, pool: str, units: list[UnitView]) -> list[UnitView]:
        """The best fitting unit on each node, best nodes first, at most ``req.nodes``."""
        best: dict[str, UnitView] = {}
        for unit in sorted(units, key=lambda u: self._rank(req, pool, u)):
            if self._fits(req, pool, unit):
                best.setdefault(unit.node_id, unit)
        return sorted(best.values(), key=lambda u: self._rank(req, pool, u))[: req.nodes]

    def choose(
        self,
        req: StepRequirements,
        live: list[UnitView],
        planned: list[UnitView] | None = None,
        legacy_workers: int = 0,
        task_id: str | None = None,
    ) -> Decision:
        """Where the step goes. With ``task_id`` (a step that ``enter``-ed), steps ahead of it by fair share take
        the free units they fit first."""
        known = self._known(live, planned)
        if req.nodes > 1:
            return self._choose_gang(req, known, task_id)
        if not known:
            return Decision(shared=True, reason="no compute units; any worker may take it")

        pool = self._pool(req, known)
        fitting = [unit for unit in known if self._fits(req, pool, unit)]
        free = [u for u in fitting if u.online and not u.busy and u.unit_id not in self.claims]
        if free:
            left, ahead = self._after_those_ahead(task_id, known, free)
            if left:
                best = min(left, key=lambda unit: self._rank(req, pool, unit))
                return Decision(unit_id=best.unit_id, reason=f"placed on {best.unit_id}")
            return Decision(wait=True, reason=f"waiting for a unit ({req.describe()}): {ahead}")
        if fitting:
            running = [unit for unit in fitting if unit.online]
            state = "busy" if running else "not running"
            count = len(running or fitting)
            hint = ""
            if not running:
                names = ", ".join(sorted(unit.unit_id for unit in fitting)[:MAX_NAMED_UNITS])
                hint = f" ({names}); start the node agent of that machine, or remove the machine on the Compute screen"
            return Decision(
                wait=True, reason=f"waiting for a unit ({req.describe()}): {count} matching {state}{hint}"
            )
        if legacy_workers:
            return Decision(shared=True, reason="no compute unit fits; sent to workers without an agent")
        raise PlacementError(f"No compute unit can run this step ({req.describe()}): {self._why(req, pool, known)}")

    def _choose_gang(self, req: StepRequirements, known: list[UnitView], task_id: str | None) -> Decision:
        """K units on K different nodes, all free now, or wait (§8.4). Workers without an agent cannot take part."""
        what = f"{req.nodes} units on {req.nodes} nodes ({req.describe()})"
        if not known:
            raise PlacementError(f"No compute units for {what}: a multi-node step runs only on node agents' units")
        pool = self._pool(req, known)
        fitting = [unit for unit in known if self._fits(req, pool, unit)]
        nodes = {unit.node_id for unit in fitting}
        if len(nodes) < req.nodes:
            reason = f"only {len(nodes)} node{'s' if len(nodes) != 1 else ''} have a fitting unit"
            raise PlacementError(f"No compute units for {what}: {reason}")
        free = [u for u in fitting if u.online and not u.busy and u.unit_id not in self.claims]
        left, ahead = self._after_those_ahead(task_id, known, free)
        picked = self._gang(req, pool, left)
        if len(picked) == req.nodes:
            ids = [unit.unit_id for unit in picked]
            return Decision(unit_id=ids[0], unit_ids=ids, reason=f"placed on {', '.join(ids)}")
        if len(left) < len(free) and ahead:
            return Decision(wait=True, reason=f"waiting for {what}: {ahead}")
        ready = len({unit.node_id for unit in left})
        return Decision(wait=True, reason=f"waiting for {what}: {ready} of {req.nodes} nodes have a free unit")

    def _after_those_ahead(self, task_id: str | None, known: list[UnitView], free: list[UnitView]) -> tuple[list[UnitView], str]:
        """The free units left once the steps ahead of ``task_id`` (fair share order) took the ones they fit, and
        why it waits if none is left."""
        mine = self.tickets.get(task_id) if task_id else None
        if mine is None or not any(other != task_id for other in self.tickets):
            return free, ""
        now = self.clock()
        order = self._order(mine, now)
        ahead = sorted(
            (t for t in self.tickets.values() if t.task_id != task_id and self._order(t, now) < order),
            key=lambda t: self._order(t, now),
        )
        left = list(free)
        projects: list[str] = []
        for ticket in ahead:
            pool = self._pool(ticket.req, known)
            if ticket.req.nodes > 1:
                theirs = self._gang(ticket.req, pool, left)
                # A gang takes units only when all its nodes are free, unless it has waited long enough to hold them.
                if len(theirs) < ticket.req.nodes and self._order(ticket, now)[0] != 0:
                    theirs = []
            else:
                fits = [unit for unit in left if self._fits(ticket.req, pool, unit)]
                theirs = [min(fits, key=lambda unit: self._rank(ticket.req, pool, unit))] if fits else []
            for unit in theirs:
                left.remove(unit)
            if theirs:
                name = ticket.req.project_id or "default"
                if name not in projects:
                    projects.append(name)
            if not left:
                break
        reason = f"steps of {', '.join(projects)} go first (fair share: less recent use or higher priority)"
        return left, reason

    def claim(self, unit_id: str, task_id: str, unit_gpus: int = 0, ticket: str | None = None) -> None:
        """``ticket``: the ticket the task was placed under when it is not the task itself (a gang's ranks)."""
        self.claims[unit_id] = task_id
        found = self.tickets.get(ticket or task_id)
        project = found.req.project_id if found else None
        priority = found.req.priority if found else DEFAULT_PRIORITY
        self.running[task_id] = _Running(project, max(unit_gpus, 1), self.clock(), priority)

    def victim(self, req: StepRequirements, live: list[UnitView], planned: list[UnitView] | None = None) -> str | None:
        """The running step to preempt so a waiting step of ``req`` gets a unit (ISS-0450), or None: one on an online
        unit the step fits, of the same project (D23 §8.6), less urgent (a larger priority number) and not already
        giving up its unit; the least urgent first, then the newest. A multi-node step preempts nothing."""
        known = self._known(live, planned)
        if req.nodes > 1 or not known:
            return None
        pool = self._pool(req, known)
        found: list[tuple[int, float, str]] = []
        for unit in known:
            task_id = self.claims.get(unit.unit_id)
            run = self.running.get(task_id) if task_id else None
            if task_id is None or run is None or run.preempting or not unit.online:
                continue
            if run.project_id == req.project_id and run.priority > req.priority and self._fits(req, pool, unit):
                found.append((-run.priority, -run.started, task_id))
        return min(found)[2] if found else None

    def mark_preempting(self, task_id: str) -> None:
        run = self.running.get(task_id)
        if run is not None:
            run.preempting = True

    def release(self, unit_id: str | None, task_id: str) -> None:
        if unit_id is not None and self.claims.get(unit_id) == task_id:
            del self.claims[unit_id]
        run = self.running.pop(task_id, None)
        if run is not None:
            now = self.clock()
            hours = max(now - run.started, 0.0) / 3600 * run.weight
            self.usage.setdefault(run.project_id or "", deque()).append((now, hours))

    def _pool(self, req: StepRequirements, known: list[UnitView]) -> str:
        # A unit that stopped reporting and is in no plan (a machine that left) must not keep the step from falling back:
        # it would wait for that machine for ever (ISS-0684).
        expected = [unit for unit in known if unit.planned or not unit.gone]
        if req.pool_named or any(req.pool in unit.pools for unit in expected or known):
            return req.pool
        return POOL_FALLBACK.get(req.pool, req.pool)

    def _fits(self, req: StepRequirements, pool: str, unit: UnitView) -> bool:
        if unit.project_ids and req.project_id not in unit.project_ids:
            return False
        if unit.environment != req.environment:
            return False
        if req.require_node and unit.node_id != req.require_node:
            return False
        if unit.gpus < req.gpus:
            return False
        if req.deploys and not unit.deploys:
            return False
        if req.memory_gb and unit.memory_gb and unit.memory_gb < req.memory_gb:
            return False
        if pool in unit.pools:
            return True
        # A CPU step on an idle GPU unit (§8.2): only with the switch on and while no GPU step waits.
        return (
            pool == CPU_POOL
            and GPU_POOL in unit.pools
            and self._idle_gpu_takes_cpu()
            and not self.waiting[GPU_POOL]
            and not req.pool_named
        )

    def _idle_gpu_takes_cpu(self) -> bool:
        if self.idle_gpu_takes_cpu is not None:
            return self.idle_gpu_takes_cpu
        from backend.core.platform.config import settings

        return bool(settings.COMPUTE_IDLE_GPU_TAKES_CPU)

    @staticmethod
    def _rank(req: StepRequirements, pool: str, unit: UnitView) -> tuple[int, int, int, int, str]:
        return (
            0 if pool in unit.pools else 1,
            0 if unit.project_ids else 1,  # a project's own units first, keeping shared ones for the others
            0 if req.prefer_node and unit.node_id == req.prefer_node else 1,
            unit.gpus - req.gpus,
            unit.unit_id,
        )

    @staticmethod
    def _why(req: StepRequirements, pool: str, known: list[UnitView]) -> str:
        if req.require_node and not any(unit.node_id == req.require_node for unit in known):
            return f"node {req.require_node} has no units"
        project = req.project_id or "default"
        reserved = any(unit.project_ids for unit in known)
        known = [unit for unit in known if not unit.project_ids or req.project_id in unit.project_ids]
        if not known:
            return f"every unit is reserved for projects other than {project}"
        if not any(unit.environment == req.environment for unit in known):
            return f"no unit runs environment {req.environment}"
        known = [unit for unit in known if unit.environment == req.environment]
        if req.deploys:
            known = [unit for unit in known if unit.deploys]
            if not known:
                return "no unit can deploy: none reaches Docker or a deploy runner"
        if not any(pool in unit.pools for unit in known):
            return f"no unit {f'open to project {project} ' if reserved else ''}takes pool {pool}"
        most = max((unit.gpus for unit in known if pool in unit.pools), default=0)
        if most < req.gpus:
            return f"the largest {pool} unit has {most} GPU{'s' if most != 1 else ''}"
        return "no unit has enough memory"


_placer: Placer | None = None


def get_placer() -> Placer:
    global _placer
    if _placer is None:
        _placer = Placer()
    return _placer
