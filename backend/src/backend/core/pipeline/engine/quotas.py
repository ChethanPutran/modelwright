"""Per-project compute quotas, enforced where the executor admits a step (d21 "Compute").

A project is limited in concurrent steps, reserved memory and GPU-hours per month; ``COMPUTE_QUOTA_*`` are the
defaults (0 = unlimited) and ``QuotaStore`` keeps per-project overrides (``<USER_CONFIG_PATH>/compute_quotas.json``).
With ``COMPUTE_ENFORCE_BUDGET`` a GPU step is also refused once the month's cost has reached the budget.

``QuotaGate.admit`` answers for one ready step:

- ``admit``: the step is claimed (it counts against its project until ``release``);
- ``wait``: a limit that frees up when something finishes (concurrent steps, memory) holds it back; the reason is
  shown as the step's queue reason. With ``COMPUTE_PREEMPTION`` the gate first asks the executor to stop
  lower-priority running steps (of the same project) that would make room; those steps are queued again;
- ``refuse``: it cannot start this month or at all (GPU-hours or budget used up, reservation larger than the quota),
  so the step fails with the reason instead of waiting.

Executions the orchestrator did not register (tests, direct executor use) are not limited.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError

from backend.core.engines.runs.models import Pipeline, PipelineNode
from backend.core.pipeline.engine.scheduler import node_requirements
from backend.core.platform.config import settings

if TYPE_CHECKING:
    from backend.core.pipeline.engine.run_store import RunStore

logger = logging.getLogger(__name__)

QUOTAS_FILE_NAME = "compute_quotas.json"
USAGE_CACHE_SECONDS = 60.0
GIB_DECIMALS = 2
DEFAULT_PRIORITY = 2  # JobPriority.NORMAL; lower numbers are more urgent (CRITICAL = 0 ... BACKGROUND = 4)

Outcome = Literal["admit", "wait", "refuse"]


class ProjectQuota(BaseModel):
    """A project's limits; None keeps the platform default (``COMPUTE_QUOTA_*``), 0 means unlimited."""

    max_concurrent_steps: int | None = Field(default=None, ge=0, le=10_000)
    gpu_hours_per_month: float | None = Field(default=None, ge=0)
    memory_gb: float | None = Field(default=None, ge=0)


class EffectiveQuota(BaseModel):
    """The limits in force for a project (0 = unlimited)."""

    max_concurrent_steps: int
    gpu_hours_per_month: float
    memory_gb: float


@dataclass(frozen=True)
class Admission:
    outcome: Outcome
    reason: str = ""


ADMIT = Admission("admit")


@dataclass
class StepClaim:
    """A running step counted against its project's quota."""

    execution_id: UUID
    node_id: str
    project_id: str
    priority: int
    memory_gb: float
    node_name: str
    is_gpu: bool
    started_at: float = field(default_factory=time.monotonic)
    preempting: bool = False


@dataclass(frozen=True)
class _Execution:
    project_id: str
    priority: int


class QuotaStore:
    """Per-project quota overrides in a JSON file (small, written rarely)."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path or Path(settings.USER_CONFIG_PATH) / QUOTAS_FILE_NAME

    def _read(self) -> dict[str, ProjectQuota]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.error("Could not read compute quotas from %s: %s", self.path, exc)
            return {}
        found: dict[str, ProjectQuota] = {}
        for project_id, entry in (raw if isinstance(raw, dict) else {}).items():
            try:
                found[str(project_id)] = ProjectQuota.model_validate(entry)
            except ValidationError as exc:
                logger.error("Ignoring the quota of project %s: %s", project_id, exc)
        return found

    def all(self) -> dict[str, ProjectQuota]:
        with self._lock:
            return self._read()

    def get(self, project_id: str) -> ProjectQuota:
        return self.all().get(project_id, ProjectQuota())

    def set(self, project_id: str, quota: ProjectQuota) -> None:
        with self._lock:
            found = self._read()
            found[project_id] = quota
            self._write(found)

    def clear(self, project_id: str) -> bool:
        with self._lock:
            found = self._read()
            existed = found.pop(project_id, None) is not None
            self._write(found)
            return existed

    def _write(self, found: dict[str, ProjectQuota]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({k: v.model_dump() for k, v in found.items()}, indent=2), encoding="utf-8")
        temporary.replace(self.path)


def default_quota() -> EffectiveQuota:
    return EffectiveQuota(
        max_concurrent_steps=settings.COMPUTE_QUOTA_MAX_CONCURRENT_STEPS,
        gpu_hours_per_month=settings.COMPUTE_QUOTA_GPU_HOURS_MONTH,
        memory_gb=settings.COMPUTE_QUOTA_MEMORY_GB,
    )


def resolve(override: ProjectQuota) -> EffectiveQuota:
    base = default_quota()
    return EffectiveQuota(
        max_concurrent_steps=base.max_concurrent_steps
        if override.max_concurrent_steps is None
        else override.max_concurrent_steps,
        gpu_hours_per_month=base.gpu_hours_per_month
        if override.gpu_hours_per_month is None
        else override.gpu_hours_per_month,
        memory_gb=base.memory_gb if override.memory_gb is None else override.memory_gb,
    )


class MonthUsage(BaseModel):
    """This month's GPU-hours per project and the total cost (from the cost report)."""

    gpu_hours: dict[str, float] = Field(default_factory=dict)
    total_cost: float = 0.0
    budget: float = 0.0


UsageProvider = Callable[[], Awaitable[MonthUsage]]
Preemptor = Callable[[UUID, str], bool]


async def month_usage_from_run_history(run_store: RunStore | None) -> MonthUsage:
    """The month's GPU-hours per project and cost, from the run history (the Compute cost report). Without a run store
    there is no history, so nothing is counted."""
    if run_store is None:
        return MonthUsage()
    from backend.core.pipeline.compute.costs import cost_report, current_month
    from backend.core.pipeline.compute.samples import get_sample_store

    report = await cost_report(current_month(), run_store, get_sample_store(), {})
    return MonthUsage(
        gpu_hours={row["project_id"]: row["gpu_hours"] for row in report["by_project"]},
        total_cost=report["total"],
        budget=report["budget"] or 0.0,
    )


class QuotaGate:
    """Admission of ready steps against the project quotas, with optional preemption (see the module docstring)."""

    def __init__(
        self,
        store: QuotaStore | None = None,
        usage_provider: UsageProvider | None = None,
        preemptor: Preemptor | None = None,
    ) -> None:
        self.store = store or QuotaStore()
        self._run_store_getter: Callable[[], RunStore | None] = lambda: None
        self.usage_provider = usage_provider or self._usage_from_run_history
        self.preemptor = preemptor
        self._executions: dict[UUID, _Execution] = {}
        self._claims: dict[tuple[UUID, str], StepClaim] = {}
        self._usage: MonthUsage | None = None
        self._usage_read_at = 0.0

    def register_execution(self, execution_id: UUID, project_id: str, priority: int = DEFAULT_PRIORITY) -> None:
        self._executions[execution_id] = _Execution(project_id, priority)

    def unregister_execution(self, execution_id: UUID) -> None:
        self._executions.pop(execution_id, None)
        for key in [k for k in self._claims if k[0] == execution_id]:
            del self._claims[key]

    def release(self, execution_id: UUID, node_id: str) -> None:
        self._claims.pop((execution_id, node_id), None)

    def effective(self, project_id: str) -> EffectiveQuota:
        return resolve(self.store.get(project_id))

    def running(self, project_id: str) -> list[StepClaim]:
        return [c for c in self._claims.values() if c.project_id == project_id]

    def usage(self, project_id: str) -> dict[str, Any]:
        claims = self.running(project_id)
        return {
            "running_steps": len(claims),
            "reserved_memory_gb": round(sum(c.memory_gb for c in claims), GIB_DECIMALS),
        }

    async def month_usage(self) -> MonthUsage:
        """The month's usage, read at most every ``USAGE_CACHE_SECONDS`` (it scans the run history)."""
        if self._usage is None or time.monotonic() - self._usage_read_at > USAGE_CACHE_SECONDS:
            try:
                self._usage = await self.usage_provider()
            except Exception:  # boundary: no run history must not stop steps; the count-based limits still apply
                logger.exception("Could not read this month's GPU usage; GPU-hour quotas are not checked now")
                self._usage = self._usage or MonthUsage()
            self._usage_read_at = time.monotonic()
        return self._usage

    async def admit(self, execution_id: UUID, node: PipelineNode, pipeline: Pipeline) -> Admission:
        """Admit, hold or refuse one ready step; an admitted step is claimed until ``release``."""
        execution = self._executions.get(execution_id)
        if execution is None:
            return ADMIT
        from backend.core.pipeline.compute.metering import GPU_STEP_TYPES

        node_type = str(getattr(node.type, "value", node.type))
        is_gpu = node_type in GPU_STEP_TYPES
        memory = node_requirements(node, pipeline)[1]
        project = execution.project_id
        quota = self.effective(project)

        refused = await self._refusal(project, quota, is_gpu, memory)
        if refused:
            return Admission("refuse", refused)
        waiting = self._wait_reason(project, quota, memory)
        if waiting:
            if settings.COMPUTE_PREEMPTION and self._preempt_for(execution, project, quota, memory):
                waiting += "; stopping lower-priority steps of the project to make room"
            return Admission("wait", waiting)
        self._claims[(execution_id, node.id)] = StepClaim(
            execution_id, node.id, project, execution.priority, memory, node.name, is_gpu
        )
        return ADMIT

    async def _refusal(self, project: str, quota: EffectiveQuota, is_gpu: bool, memory: float) -> str:
        if quota.memory_gb and memory > quota.memory_gb:
            return (
                f"The step reserves {memory:g} GB of memory but the project quota allows {quota.memory_gb:g} GB in "
                "total. Lower the step's memory_gb or ask an admin to raise the quota (Compute > Quotas)."
            )
        if not is_gpu:
            return ""
        month = await self.month_usage()
        used = month.gpu_hours.get(project, 0.0)
        if quota.gpu_hours_per_month and used >= quota.gpu_hours_per_month:
            return (
                f"The project used {used:.1f} of its {quota.gpu_hours_per_month:g} GPU-hours this month. "
                "Ask an admin to raise the quota (Compute > Quotas) or wait for next month."
            )
        if settings.COMPUTE_ENFORCE_BUDGET and month.budget and month.total_cost >= month.budget:
            return (
                f"The monthly compute budget is used up ({month.total_cost:g} of {month.budget:g} "
                f"{settings.COMPUTE_CURRENCY}) and COMPUTE_ENFORCE_BUDGET is on. Raise COMPUTE_MONTHLY_BUDGET "
                "or wait for next month."
            )
        return ""

    def _wait_reason(self, project: str, quota: EffectiveQuota, memory: float) -> str:
        claims = self.running(project)
        if quota.max_concurrent_steps and len(claims) >= quota.max_concurrent_steps:
            return (
                f"Queued: the project is running {len(claims)} of {quota.max_concurrent_steps} "
                "concurrent steps allowed by its quota"
            )
        reserved = sum(c.memory_gb for c in claims)
        if quota.memory_gb and reserved + memory > quota.memory_gb:
            return (
                f"Queued: the step needs {memory:g} GB and the project has {reserved:g} of its "
                f"{quota.memory_gb:g} GB memory quota reserved"
            )
        return ""

    def victims(self, priority: int, *, project: str | None, slots_over: int, memory_to_free: float) -> list[StepClaim]:
        """Lower-priority running steps (of ``project``, or any when None) to stop so ``slots_over`` steps and
        ``memory_to_free`` GB are freed: least urgent first, newest first. Empty when they cannot free enough."""
        pool = sorted(
            (
                c
                for c in self._claims.values()
                if c.priority > priority and not c.preempting and (project is None or c.project_id == project)
            ),
            key=lambda c: (-c.priority, -c.started_at),
        )
        chosen: list[StepClaim] = []
        slots, memory = slots_over, memory_to_free
        for claim in pool:
            if slots <= 0 and memory <= 0:
                break
            chosen.append(claim)
            slots -= 1
            memory -= claim.memory_gb
        return chosen if slots <= 0 and memory <= 0 else []

    def _preempt_for(self, execution: _Execution, project: str, quota: EffectiveQuota, memory: float) -> bool:
        claims = self.running(project)
        slots_over = (
            len(claims) - quota.max_concurrent_steps + 1
            if quota.max_concurrent_steps and len(claims) >= quota.max_concurrent_steps
            else 0
        )
        reserved = sum(c.memory_gb for c in claims)
        memory_over = reserved + memory - quota.memory_gb if quota.memory_gb else 0.0
        return self.preempt(execution.priority, project=project, slots_over=slots_over, memory_to_free=memory_over)

    def preempt(self, priority: int, *, project: str | None, slots_over: int = 0, memory_to_free: float = 0.0) -> bool:
        """Stop the steps ``victims`` picks (the executor queues them again); False when none can help."""
        if self.preemptor is None or not settings.COMPUTE_PREEMPTION:
            return False
        stopped = False
        for claim in self.victims(priority, project=project, slots_over=slots_over, memory_to_free=memory_to_free):
            if self.preemptor(claim.execution_id, claim.node_id):
                claim.preempting = True
                stopped = True
                logger.warning(
                    "Preempting step %s of project %s (priority %s) for a more urgent step",
                    claim.node_name,
                    claim.project_id,
                    claim.priority,
                )
        return stopped

    def bind_run_store(self, getter: Callable[[], RunStore | None]) -> None:
        """Where the default usage provider reads the run history (the orchestrator owns the store; the engine layer
        must not import the API dependencies)."""
        self._run_store_getter = getter

    async def _usage_from_run_history(self) -> MonthUsage:
        return await month_usage_from_run_history(self._run_store_getter())

    def priority_of(self, execution_id: UUID) -> int | None:
        found = self._executions.get(execution_id)
        return found.priority if found else None

    def project_of(self, execution_id: UUID) -> str | None:
        found = self._executions.get(execution_id)
        return found.project_id if found else None


_gate: QuotaGate | None = None


def get_quota_gate() -> QuotaGate:
    """The process's gate (the executor and the Compute API share it)."""
    global _gate
    if _gate is None:
        _gate = QuotaGate()
    return _gate
