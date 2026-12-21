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

The Placer keeps its own claims (one step per unit), so a unit is not given two steps between heartbeats. It runs in
the API process (one API instance; D23 P5).
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from backend.common.enums import NodeType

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
# A unit not heard from for this long is not running (as the Compute screen's "lost").
UNIT_HEARTBEAT_LOST_SECONDS = 60.0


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

    def describe(self) -> str:
        parts = [f"pool {self.pool}"]
        if self.gpus:
            parts.append(f"{self.gpus} GPU{'s' if self.gpus > 1 else ''}")
        if self.memory_gb:
            parts.append(f"{self.memory_gb:g} GB")
        if self.require_node:
            parts.append(f"node {self.require_node}")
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
    node = compute.get("compute_node") or resources.get("require_node")
    return StepRequirements(
        pool=pool if named else (GPU_POOL if gpus else JOB_POOLS.get(node_type, CPU_POOL)),
        pool_named=named,
        gpus=gpus,
        memory_gb=float(memory) if memory else None,
        require_node=str(node) if node else None,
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


@dataclass
class Decision:
    """``unit_id`` to send to it; ``shared`` for the shared stream; else ``wait`` with ``reason``."""

    unit_id: str | None = None
    shared: bool = False
    wait: bool = False
    reason: str = ""


def units_from_heartbeats(heartbeats: list[Any], now: float | None = None) -> tuple[list[UnitView], int]:
    """Units reported by node-agent workers, and the number of online workers without a unit (legacy workers)."""
    now = time.time() if now is None else now
    units: list[UnitView] = []
    legacy = 0
    for beat in heartbeats:
        meta = beat.metadata or {}
        online = now - beat.last_seen.timestamp() < UNIT_HEARTBEAT_LOST_SECONDS
        if not meta.get("unit_id"):
            legacy += int(online)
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
                busy=beat.active_tasks > 0,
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
        )
        for node, units in plans
        for unit in units
        if unit.desired == "running"
    ]


@dataclass
class Placer:
    idle_gpu_takes_cpu: bool | None = None  # None: the COMPUTE_IDLE_GPU_TAKES_CPU setting, read at each placement
    claims: dict[str, str] = field(default_factory=dict)  # unit id -> task id
    waiting: Counter[str] = field(default_factory=Counter)  # steps waiting per pool
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def choose(
        self,
        req: StepRequirements,
        live: list[UnitView],
        planned: list[UnitView] | None = None,
        legacy_workers: int = 0,
    ) -> Decision:
        planned = planned or []
        by_id = {unit.unit_id: unit for unit in planned}
        for unit in live:  # a live unit keeps the limits of its plan
            plan = by_id.pop(unit.unit_id, None)
            if plan is not None and unit.memory_gb is None:
                unit.memory_gb = plan.memory_gb
        known = [*live, *by_id.values()]
        if not known:
            return Decision(shared=True, reason="no compute units; any worker may take it")

        pool = self._pool(req, known)
        fitting = [unit for unit in known if self._fits(req, pool, unit)]
        free = [u for u in fitting if u.online and not u.busy and u.unit_id not in self.claims]
        if free:
            best = min(free, key=lambda unit: self._rank(req, pool, unit))
            return Decision(unit_id=best.unit_id, reason=f"placed on {best.unit_id}")
        if fitting:
            running = [unit for unit in fitting if unit.online]
            state = "busy" if running else "not running"
            count = len(running or fitting)
            return Decision(wait=True, reason=f"waiting for a unit ({req.describe()}): {count} matching {state}")
        if legacy_workers:
            return Decision(shared=True, reason="no compute unit fits; sent to workers without an agent")
        raise PlacementError(f"No compute unit can run this step ({req.describe()}): {self._why(req, pool, known)}")

    def claim(self, unit_id: str, task_id: str) -> None:
        self.claims[unit_id] = task_id

    def release(self, unit_id: str | None, task_id: str) -> None:
        if unit_id is not None and self.claims.get(unit_id) == task_id:
            del self.claims[unit_id]

    def _pool(self, req: StepRequirements, known: list[UnitView]) -> str:
        if req.pool_named or any(req.pool in unit.pools for unit in known):
            return req.pool
        return POOL_FALLBACK.get(req.pool, req.pool)

    def _fits(self, req: StepRequirements, pool: str, unit: UnitView) -> bool:
        if req.require_node and unit.node_id != req.require_node:
            return False
        if unit.gpus < req.gpus:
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
    def _rank(req: StepRequirements, pool: str, unit: UnitView) -> tuple[int, int, int, str]:
        return (
            0 if pool in unit.pools else 1,
            0 if req.prefer_node and unit.node_id == req.prefer_node else 1,
            unit.gpus - req.gpus,
            unit.unit_id,
        )

    @staticmethod
    def _why(req: StepRequirements, pool: str, known: list[UnitView]) -> str:
        if req.require_node and not any(unit.node_id == req.require_node for unit in known):
            return f"node {req.require_node} has no units"
        if not any(pool in unit.pools for unit in known):
            return f"no unit takes pool {pool}"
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
