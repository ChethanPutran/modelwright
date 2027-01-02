"""
Bridge between the pipeline engine and shared-memory orchestration.

API side
    ``SharedMemoryNodeDispatcher`` is plugged into ``PipelineExecutor`` with
    ``set_node_dispatcher``. Each ready pipeline node becomes an
    ``OrchestrationTask`` on the Redis stream; the dispatcher waits for a worker
    to finish it and returns the handler's result to the executor, which keeps
    doing DAG scheduling, per-node retries, state saving and UI events.

Worker side
    ``build_pipeline_worker`` creates a ``SharedMemoryWorker`` that runs the same
    stage handlers the API would run in-process. Handlers run in a separate
    thread so blocking work (training, Spark) cannot freeze the worker's
    heartbeat and lease renewal. Their progress updates are published on a Redis
    channel, and the API forwards them to WebSocket clients.

Stage outputs (datasets, models) are file paths, so the API and all workers
must share the data and model storage directories (same mount paths).
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from backend.core.pipeline.compute.metering import METERING_KEYS
from backend.core.pipeline.engine.control import PAUSED, controls
from backend.core.pipeline.engine.crash_resume import (
    CRASH_RESUMES_KEY,
    LOST_WORKER_KEY,
    next_attempt,
    plan_crash_resume,
)
from backend.core.pipeline.engine.hub_models import with_hub_models
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.placement import get_placer
from backend.core.platform.config import settings
from backend.core.platform.logging_config import mask_url_credentials
from backend.core.tenancy.secrets.runtime import with_secrets

from .coordinator import DistributedOrchestrationCoordinator
from .gang import GANG_PAYLOAD_KEY, GangError, GangMember, apply_rank, rank_lost
from .gang import forget as forget_gang
from .gang import rendezvous as gang_rendezvous
from .models import OrchestrationTask, TaskState
from .shared_memory import SharedMemoryStore, unit_stream
from .worker import SharedMemoryWorker

logger = logging.getLogger(__name__)

NODE_TASK_NAME = "pipeline.node"
PROGRESS_CHANNEL = "shared-memory:progress"
TERMINAL_STATES = {TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED}
# How often a step is sent again after workers of unregistered machines took it (COMPUTE_REQUIRE_REGISTRATION).
MAX_REASSIGNMENTS = 3
# The job metadata the Placer reads (the step's compute settings and node resources) and writes (D23 §8).
COMPUTE_KEY = "compute"
NODE_RESOURCES_KEY = "node_resources"
PLACEMENT_WAIT_KEY = "placement_wait"
PLACED_UNIT_KEY = "placed_unit"
PLACED_UNITS_KEY = "placed_units"  # every unit of a multi-node step, rank 0 first
# How often a waiting step asks the Placer again, and how long stored plans are cached between asks.
PLACEMENT_RETRY_SECONDS = 2.0
# How often a step that keeps waiting for a unit says so again in the run's log, so the log shows it is still alive.
PLACEMENT_REMINDER_SECONDS = 30.0
PLANS_CACHE_SECONDS = 15.0

# Fields copied from the worker's copy of a job back onto the API's copy.
_SYNCED_JOB_FIELDS = ("status", "progress", "result", "error", "metrics", "started_at", "completed_at")


class RemoteNodeError(RuntimeError):
    """A pipeline node failed or was cancelled on a shared-memory worker."""


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _project_and_priority(execution_id: Any, default_priority: int) -> tuple[str | None, int]:
    """The project and priority of the run a step belongs to (the quota gate registers every run), for unit
    reservations and fair share (D23 §8.6)."""
    from backend.core.pipeline.engine.quotas import get_quota_gate

    try:
        key = execution_id if isinstance(execution_id, UUID) else UUID(str(execution_id))
    except ValueError:
        return None, default_priority
    gate = get_quota_gate()
    priority = gate.priority_of(key)
    return gate.project_of(key), default_priority if priority is None else priority


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (UUID, Path)):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return str(value)


def to_json_safe(value: Any) -> Any:
    """Convert a value to plain JSON types (unknown objects become strings)."""
    return json.loads(json.dumps(value, default=_json_default))


def serialize_job(job: Any) -> dict[str, Any]:
    """Turn a pipeline job (BaseJob or NodeJobProxy) into a JSON payload."""
    from backend.common.job_models import BaseJob
    from backend.core.pipeline.engine.executor import NodeJobProxy

    if isinstance(job, BaseJob):
        return {"kind": "base_job", "class": type(job).__name__, "data": to_json_safe(job.model_dump())}
    if isinstance(job, NodeJobProxy):
        return {"kind": "node_proxy", "data": to_json_safe(job.to_dict())}
    raise TypeError(f"Cannot send job of type {type(job).__name__} to a shared-memory worker")


def deserialize_job(payload: dict[str, Any]) -> Any:
    """Rebuild a job serialized with ``serialize_job``."""
    from backend.common import job_models
    from backend.core.pipeline.engine.executor import NodeJobProxy

    kind = payload.get("kind")
    data = payload.get("data") or {}
    if kind == "base_job":
        job_cls = getattr(job_models, payload.get("class", ""), None)
        if not (isinstance(job_cls, type) and issubclass(job_cls, job_models.BaseJob)):
            raise ValueError(f"Unknown job class: {payload.get('class')!r}")
        return job_cls.model_validate(data)
    if kind == "node_proxy":
        data = dict(data)
        for key in ("job_id", "execution_id", "pipeline_id"):
            try:
                data[key] = UUID(str(data[key]))
            except (KeyError, TypeError, ValueError):
                pass
        return NodeJobProxy.from_dict(data)
    raise ValueError(f"Unknown job payload kind: {kind!r}")


# Worker side: jobs this process is running, so a progress event can carry the job's chart series.
_running_jobs: dict[str, Any] = {}


def _apply_stage_status(local_job: Any, status: dict[str, Any] | None, series: list[Any] | None) -> None:
    """Apply a worker's live stage status and metric series to the API's copy of the job (ISS-0040)."""
    meta = getattr(local_job, "metadata", None)
    if not isinstance(meta, dict):
        return
    if status:
        meta["stage_status"] = status
        if status.get("progress") is not None and hasattr(local_job, "progress"):
            local_job.progress = status["progress"]
    if series:
        meta[METRIC_SERIES_KEY] = series


def sync_job(local_job: Any, remote_payload: dict[str, Any] | None) -> None:
    """Copy status/progress/result from the worker's job onto the local job."""
    if not remote_payload:
        return
    try:
        remote_job = deserialize_job(remote_payload)
    except Exception:
        logger.warning("Could not read the worker's job state", exc_info=True)
        return
    for field in _SYNCED_JOB_FIELDS:
        if hasattr(remote_job, field) and hasattr(local_job, field):
            try:
                setattr(local_job, field, getattr(remote_job, field))
            except (AttributeError, TypeError, ValueError):  # read-only or rejected by the job model
                logger.debug("Could not copy %s from the worker's job", field, exc_info=True)
    # The final chart series (live updates arrive as "stage" events while the step runs).
    remote_meta = getattr(remote_job, "metadata", None) or {}
    _apply_stage_status(local_job, None, remote_meta.get(METRIC_SERIES_KEY))
    local_meta = getattr(local_job, "metadata", None)
    if isinstance(local_meta, dict):
        local_meta.update({k: remote_meta[k] for k in (*METERING_KEYS, CRASH_RESUMES_KEY) if k in remote_meta})


# ---------------------------------------------------------------------------
# API side
# ---------------------------------------------------------------------------


class SharedMemoryNodeDispatcher:
    """Runs pipeline nodes on shared-memory workers (see module docstring)."""

    def __init__(
        self,
        redis_url: str | None = None,
        poll_interval_seconds: float = 0.5,
        timeout_seconds: float | None = None,
        lease_seconds: int | None = None,
        run_coordinator: bool = True,
        forward_progress: bool = True,
        stall_seconds: float | None = None,
    ) -> None:
        self.redis_url = redis_url or settings.REDIS_URL
        self.poll_interval_seconds = poll_interval_seconds
        configured_timeout = settings.SHARED_MEMORY_NODE_TIMEOUT_SECONDS
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else (configured_timeout or None)
        self.lease_seconds = lease_seconds or settings.SHARED_MEMORY_LEASE_SECONDS
        self.stall_seconds = stall_seconds if stall_seconds is not None else settings.SHARED_MEMORY_STALL_TIMEOUT_SECONDS
        self._progress_at: dict[str, float] = {}  # job id -> when its step last showed progress (loop time)
        self.run_coordinator = run_coordinator
        self.forward_progress = forward_progress

        self.store: SharedMemoryStore | None = None
        self.coordinator: DistributedOrchestrationCoordinator | None = None
        self._progress_task: asyncio.Task[None] | None = None
        self._jobs: dict[str, Any] = {}  # job id -> the API's job, while its node runs remotely
        self._task_steps: dict[str, tuple[Any, str]] = {}  # task id -> (execution id, node id), for preemption
        self._registered_workers: set[str] = set()  # workers seen with an active registration (early check only)
        self._plans: tuple[float, list[Any]] = (0.0, [])  # stored node plans, cached (D23 placement)

    async def start(self) -> None:
        self.store = SharedMemoryStore(self.redis_url)
        try:
            await self.store.ping()
        except Exception as exc:
            raise RuntimeError(
                f"ORCHESTRATION_BACKEND=shared_memory but Redis at {mask_url_credentials(self.redis_url)} is unreachable: {exc}"
            ) from exc
        await self.store.ensure_consumer_group()

        if self.run_coordinator:
            # Requeues delayed retries and reports dead workers. Safe to run
            # alongside a standalone coordinator process.
            self.coordinator = DistributedOrchestrationCoordinator(store=SharedMemoryStore(self.redis_url))
            await self.coordinator.start()

        if self.forward_progress:
            self._progress_task = asyncio.create_task(self._forward_progress(), name="shared-memory-progress")
        logger.info("Shared-memory node dispatcher started (redis=%s)", mask_url_credentials(self.redis_url))

    async def stop(self) -> None:
        if self._progress_task is not None:
            self._progress_task.cancel()
            try:
                await self._progress_task
            except asyncio.CancelledError:
                pass
            self._progress_task = None
        if self.coordinator is not None:
            await self.coordinator.stop()
            self.coordinator = None
        if self.store is not None:
            await self.store.close()
            self.store = None

    async def available_resources(self) -> dict[str, float]:
        """What a step can count on before it is sent: the CPUs and free memory of the freest running worker, from the
        heartbeats (ISS-0721). Unlimited when no worker says, or a planned unit is not running: the Placer then decides
        where the step goes, or why it waits."""
        from backend.core.pipeline.engine.placement import UNIT_HEARTBEAT_LOST_SECONDS, units_from_plans

        unlimited = {"cpu": float("inf"), "memory": float("inf")}
        if self.store is None:
            return unlimited
        now = time.time()
        live = [
            beat.metadata or {}
            for beat in await self.store.list_worker_heartbeats()
            if now - beat.last_seen.timestamp() < UNIT_HEARTBEAT_LOST_SECONDS
        ]
        running = {meta.get("unit_id") for meta in live}
        if not live or any(unit.unit_id not in running for unit in units_from_plans(await self._stored_plans())):
            return unlimited
        cpus: list[float] = []
        free: list[float] = []
        for meta in live:
            hardware, usage = meta.get("hardware") or {}, meta.get("usage") or {}
            if not hardware.get("memory_gb") or usage.get("memory_percent") is None:
                return unlimited
            cpus.append(float(hardware.get("cpu_count") or 0) or float("inf"))
            free.append(float(hardware["memory_gb"]) * (1 - float(usage["memory_percent"]) / 100))
        return {"cpu": max(cpus), "memory": max(free)}

    async def dispatch(self, node_type: str, job: Any) -> Any:
        """Send one node to the workers and wait for its result.

        With ``COMPUTE_REQUIRE_REGISTRATION``, a task taken by a worker whose heartbeat names no active registration
        is cancelled and sent again (up to ``MAX_REASSIGNMENTS`` times), and a result not signed by a registered
        machine is refused (ISS-0186)."""
        if self.store is None:
            raise RuntimeError("SharedMemoryNodeDispatcher.start() has not been called")

        from backend.core.pipeline.engine.placement import PlacementError, step_requirements

        execution_id = getattr(job, "execution_id", None)
        meta = job.metadata if isinstance(getattr(job, "metadata", None), dict) else {}
        try:
            requirements = step_requirements(node_type, meta.get(COMPUTE_KEY), meta.get(NODE_RESOURCES_KEY))
        except ValueError as exc:
            raise RemoteNodeError(f"{node_type} node has invalid compute settings: {exc}") from exc
        project_id, priority = _project_and_priority(execution_id, requirements.priority)
        requirements = dataclasses.replace(requirements, project_id=project_id, priority=priority)
        if requirements.nodes > 1:
            return await self._dispatch_gang(node_type, job, requirements, meta, execution_id)
        self._jobs[str(job.job_id)] = job
        carried: dict[str, Any] | None = None  # from the task of a lost unit, for the one that replaces it
        try:
            for _ in range(MAX_REASSIGNMENTS + 1):
                task = OrchestrationTask(
                    name=NODE_TASK_NAME,
                    payload={"node_type": node_type, **(carried or {"job": serialize_job(job)})},
                    # The pipeline executor already retries nodes per their retry
                    # policy; retrying here as well would multiply attempts.
                    max_retries=0,
                    lease_seconds=self.lease_seconds,
                    tags=[f"node_type:{node_type}", f"execution:{execution_id}"],
                )
                try:
                    unit_id = await self._place(requirements, task, meta, job)
                except PlacementError as exc:
                    raise RemoteNodeError(str(exc)) from exc
                node_id = getattr(job, "node_id", None)
                if execution_id is not None and node_id:
                    self._task_steps[str(task.task_id)] = (execution_id, str(node_id))
                try:
                    await self.store.enqueue_task(task, stream=unit_stream(unit_id) if unit_id else None)
                    logger.info("Dispatched %s node as task %s to %s", node_type, task.task_id, unit_id or "any worker")
                    final = await self._wait(node_type, task, job, unit_id)
                finally:
                    self._task_steps.pop(str(task.task_id), None)
                    get_placer().release(unit_id, str(task.task_id))
                if final.state in TERMINAL_STATES:
                    break
                if unit_id is not None and await self._unit_lost(unit_id):
                    logger.warning("Unit %s stopped reporting while it had task %s; placing the step again",
                                   unit_id, task.task_id)
                    carried = {**next_attempt(final.payload), LOST_WORKER_KEY: True}
                else:
                    logger.warning(
                        "Worker %s took task %s but its machine is not registered; sending the step again",
                        final.assigned_worker, task.task_id,
                    )
                await self._cancel(task.task_id)
            else:
                raise RemoteNodeError(
                    f"{node_type} node was sent {MAX_REASSIGNMENTS + 1} times without finishing: its units stopped "
                    "reporting, or workers of unregistered machines took it (register them or stop them)"
                )
        finally:
            self._jobs.pop(str(job.job_id), None)
            self._progress_at.pop(str(job.job_id), None)
        return await self._finish(node_type, job, final)

    async def _finish(self, node_type: str, job: Any, final: OrchestrationTask) -> Any:
        """The step's result from its finished task (rank 0's for a multi-node step)."""
        output = final.result or {}
        if settings.COMPUTE_REQUIRE_REGISTRATION and final.state != TaskState.CANCELLED:
            from backend.core.pipeline.compute.join import verify_result
            from backend.core.pipeline.compute.registration_store import get_registration_store

            refused = await verify_result(get_registration_store(), str(final.task_id), output)
            if refused is not None:
                logger.warning("Refused the result of task %s from %s: %s", final.task_id, final.assigned_worker,
                               refused)
                raise RemoteNodeError(f"{node_type} node's result was refused: {refused}")
        sync_job(job, output.get("job"))
        if final.state == TaskState.SUCCEEDED:
            return output.get("result")
        if final.state == TaskState.CANCELLED:
            raise RemoteNodeError(f"{node_type} node was cancelled (task {final.task_id})")
        raise RemoteNodeError(final.error or f"{node_type} node failed (task {final.task_id})")

    async def _announce(self, job: Any, message: str, level: str = "info") -> None:
        """Put one line in the step's log and send it to the run page, so a step that is not running yet says why
        (the reporter is the one every handler uses; a failure to report never stops the step)."""
        from backend.core.pipeline.engine.handlers import base_handler

        execution_id = getattr(job, "execution_id", None)
        if job is None or not execution_id or base_handler.stage_reporter is None:
            return
        try:
            await base_handler.stage_reporter(
                str(execution_id), getattr(job, "node_id", None), str(job.job_id),
                {"node_status": "queued", "message": message, "level": level},
            )
        except Exception:
            logger.debug("Could not report the placement of %s", getattr(job, "job_id", None), exc_info=True)

    async def _place(
        self, requirements: Any, task: OrchestrationTask, meta: dict[str, Any], job: Any = None
    ) -> str | None:
        """The unit the step goes to (None: the shared stream). Waits while every fitting unit is busy or not running,
        keeping the reason in the job's metadata for the queue view; raises PlacementError if none could ever fit."""
        from backend.core.pipeline.engine.placement import units_from_heartbeats, units_from_plans

        if self.store is None:
            raise RuntimeError("The shared-memory dispatcher is not started")
        placer = get_placer()
        task_id = str(task.task_id)
        placer.enter(task_id, requirements)
        waiting = False
        waited_since = last_said = 0.0
        preempted: str | None = None  # the task asked to give up its unit for this step, while it still runs
        try:
            while True:
                live, legacy = units_from_heartbeats(
                    await self.store.list_worker_heartbeats(), deploying=requirements.deploys
                )
                planned = units_from_plans(await self._stored_plans())
                async with placer.lock:
                    decision = placer.choose(requirements, live, planned, legacy, task_id=task_id)
                    if decision.unit_id is not None:
                        gpus = next((u.gpus for u in [*live, *planned] if u.unit_id == decision.unit_id), 0)
                        placer.claim(decision.unit_id, task_id, gpus)
                    if preempted is not None and preempted not in placer.running:
                        preempted = None
                    if decision.wait and settings.COMPUTE_PREEMPTION and preempted is None:
                        victim = placer.victim(requirements, live, planned)
                        preempted = victim if victim is not None and self._preempt_task(victim) else None
                    if decision.wait and preempted is not None:
                        decision.reason += "; a lower-priority step is saving a checkpoint to give up its unit"
                if not decision.wait:
                    meta.pop(PLACEMENT_WAIT_KEY, None)
                    if decision.unit_id is not None:
                        meta[PLACED_UNIT_KEY] = decision.unit_id
                    if waiting:
                        await self._announce(job, f"Placed after {time.monotonic() - waited_since:.0f}s: {decision.reason}")
                    return decision.unit_id
                if not waiting:
                    waiting = True
                    waited_since = last_said = time.monotonic()
                    placer.waiting[requirements.pool] += 1
                    logger.info("Task %s %s", task.task_id, decision.reason)
                    await self._announce(job, f"Not started yet: {decision.reason}", "warning")
                elif time.monotonic() - last_said >= PLACEMENT_REMINDER_SECONDS:
                    last_said = time.monotonic()
                    await self._announce(
                        job, f"Still waiting after {last_said - waited_since:.0f}s: {decision.reason}", "warning"
                    )
                meta[PLACEMENT_WAIT_KEY] = {"pool": requirements.pool, "reason": decision.reason}
                await asyncio.sleep(PLACEMENT_RETRY_SECONDS)
        finally:
            placer.leave(task_id)
            if waiting:
                placer.waiting[requirements.pool] -= 1

    def _preempt_task(self, task_id: str) -> bool:
        """Ask the step running as ``task_id`` to checkpoint and give up its unit (the executor's ``preempt_node``,
        which queues it again to resume from the checkpoint; ISS-0450). False when this process does not run it."""
        from backend.core.pipeline.engine.quotas import get_quota_gate

        step = self._task_steps.get(task_id)
        preemptor = get_quota_gate().preemptor
        if step is None or preemptor is None or not preemptor(*step):
            return False
        get_placer().mark_preempting(task_id)
        logger.warning("Preempting task %s (step %s) for a more urgent step waiting for its unit", task_id, step[1])
        return True

    # -- multi-node steps (D23 §8.4) ------------------------------------------------------------------------------

    async def _dispatch_gang(
        self, node_type: str, job: Any, requirements: Any, meta: dict[str, Any], execution_id: Any
    ) -> Any:
        """Send the step to ``requirements.nodes`` units on as many nodes at once. If a rank fails the step fails
        as a whole (the executor's retry policy may run it again); if a unit stops reporting, the whole gang is
        placed again."""
        from backend.core.pipeline.engine.placement import PlacementError

        if self.store is None:
            raise RuntimeError("The shared-memory dispatcher is not started")
        size = requirements.nodes
        self._jobs[str(job.job_id)] = job
        carried: dict[str, Any] | None = None
        try:
            for _ in range(MAX_REASSIGNMENTS + 1):
                gang_id = uuid4().hex
                tasks = [
                    OrchestrationTask(
                        name=NODE_TASK_NAME,
                        payload={
                            "node_type": node_type,
                            **(carried or {"job": serialize_job(job)}),
                            GANG_PAYLOAD_KEY: GangMember(gang_id, rank, size).payload(),
                        },
                        max_retries=0,
                        lease_seconds=self.lease_seconds,
                        tags=[f"node_type:{node_type}", f"execution:{execution_id}", f"gang:{gang_id}"],
                    )
                    for rank in range(size)
                ]
                try:
                    units = await self._place_gang(requirements, gang_id, tasks, meta)
                except PlacementError as exc:
                    raise RemoteNodeError(str(exc)) from exc
                try:
                    for task, unit in zip(tasks, units, strict=True):
                        await self.store.enqueue_task(task, stream=unit_stream(unit))
                    logger.info("Dispatched %s node to %d units as gang %s: %s", node_type, size, gang_id,
                                ", ".join(units))
                    outcome, index = await self._wait_gang(node_type, job, tasks, units)
                finally:
                    for task, unit in zip(tasks, units, strict=True):
                        get_placer().release(unit, str(task.task_id))
                    await forget_gang(self.store.redis, gang_id)
                if outcome == "done":
                    return await self._finish(node_type, job, await self._loaded(tasks[0]))
                for task in tasks:
                    await self._cancel(task.task_id)
                if outcome == "failed":
                    failed = await self._loaded(tasks[index])
                    raise RemoteNodeError(
                        f"{node_type} node failed on rank {index} of {size} ({units[index]}): "
                        f"{failed.error or failed.state.value}"
                    )
                logger.warning("Unit %s of gang %s stopped reporting; placing the step again", units[index], gang_id)
                carried = next_attempt((await self._loaded(tasks[0])).payload)
                plan = plan_crash_resume(carried)
                if plan is not None and plan.action == "give_up":
                    raise RemoteNodeError(plan.reason)
            raise RemoteNodeError(
                f"{node_type} node was placed {MAX_REASSIGNMENTS + 1} times without finishing: units of its nodes "
                "stopped reporting"
            )
        finally:
            self._jobs.pop(str(job.job_id), None)
            self._progress_at.pop(str(job.job_id), None)

    def _check_progress(self, node_type: str, job: Any, task: OrchestrationTask, running: bool) -> None:
        """Raise once the running step has shown no progress for ``stall_seconds`` (ISS-0706). Time spent waiting for a
        worker, or paused, does not count."""
        key, now = str(job.job_id), asyncio.get_running_loop().time()
        execution_id, node_id = getattr(job, "execution_id", None), getattr(job, "node_id", None)
        paused = execution_id is not None and (
            controls.execution_paused(execution_id) or controls.node_state(execution_id, str(node_id)) == PAUSED
        )
        if not running or paused:
            self._progress_at[key] = now
        elif self.stall_seconds and now - self._progress_at.setdefault(key, now) >= self.stall_seconds:
            raise RemoteNodeError(
                f"{node_type} node reported no progress for {self.stall_seconds:.0f}s and was stopped (task "
                f"{task.task_id}); SHARED_MEMORY_STALL_TIMEOUT_SECONDS sets the limit, 0 for none"
            )

    async def _loaded(self, task: OrchestrationTask) -> OrchestrationTask:
        found = await self.store.load_task(task.task_id) if self.store is not None else None
        return found or task

    async def _place_gang(
        self, requirements: Any, gang_id: str, tasks: list[OrchestrationTask], meta: dict[str, Any]
    ) -> list[str]:
        """The units of the gang, rank 0 first; waits like ``_place`` until all are free at once."""
        from backend.core.pipeline.engine.placement import units_from_heartbeats, units_from_plans

        if self.store is None:
            raise RuntimeError("The shared-memory dispatcher is not started")
        placer = get_placer()
        placer.enter(gang_id, requirements)
        waiting = False
        try:
            while True:
                live, legacy = units_from_heartbeats(
                    await self.store.list_worker_heartbeats(), deploying=requirements.deploys
                )
                planned = units_from_plans(await self._stored_plans())
                async with placer.lock:
                    decision = placer.choose(requirements, live, planned, legacy, task_id=gang_id)
                    if decision.unit_ids:
                        gpus = {u.unit_id: u.gpus for u in [*planned, *live]}
                        for task, unit in zip(tasks, decision.unit_ids, strict=True):
                            placer.claim(unit, str(task.task_id), gpus.get(unit, 0), ticket=gang_id)
                if decision.unit_ids:
                    meta.pop(PLACEMENT_WAIT_KEY, None)
                    meta[PLACED_UNIT_KEY] = decision.unit_ids[0]
                    meta[PLACED_UNITS_KEY] = list(decision.unit_ids)
                    return list(decision.unit_ids)
                if not waiting:
                    waiting = True
                    placer.waiting[requirements.pool] += 1
                    logger.info("Gang %s %s", gang_id, decision.reason)
                meta[PLACEMENT_WAIT_KEY] = {"pool": requirements.pool, "reason": decision.reason}
                await asyncio.sleep(PLACEMENT_RETRY_SECONDS)
        finally:
            placer.leave(gang_id)
            if waiting:
                placer.waiting[requirements.pool] -= 1

    async def _wait_gang(
        self, node_type: str, job: Any, tasks: list[OrchestrationTask], units: list[str]
    ) -> tuple[str, int]:
        """``("done", 0)`` once every rank succeeded, ``("failed", rank)`` when one ended otherwise, ``("lost",
        rank)`` when a rank's unit stopped reporting."""
        async def watch() -> tuple[str, int]:
            checked = asyncio.get_running_loop().time()
            while True:
                if self.store is None:
                    raise RuntimeError("The shared-memory dispatcher is not started")
                done = running = 0
                for rank, task in enumerate(tasks):
                    found = await self.store.load_task(task.task_id)
                    if found is not None and found.state in TERMINAL_STATES:
                        if found.state != TaskState.SUCCEEDED:
                            return ("lost" if rank_lost(found.error) else "failed"), rank
                        done += 1
                    running += found is not None and found.state == TaskState.RUNNING
                self._check_progress(node_type, job, tasks[0], running > 0)
                if done == len(tasks):
                    return "done", 0
                now = asyncio.get_running_loop().time()
                if now - checked >= PLACEMENT_RETRY_SECONDS:
                    checked = now
                    for rank, unit in enumerate(units):
                        if await self._unit_lost(unit):
                            return "lost", rank
                await asyncio.sleep(self.poll_interval_seconds)

        try:
            if self.timeout_seconds:
                return await asyncio.wait_for(watch(), self.timeout_seconds)
            return await watch()
        except TimeoutError:
            for task in tasks:
                await self._cancel(task.task_id)
            raise RemoteNodeError(f"{node_type} node did not finish within {self.timeout_seconds}s") from None
        except RemoteNodeError:
            for task in tasks:
                await self._cancel(task.task_id)
            raise
        except asyncio.CancelledError:
            for task in tasks:
                await asyncio.shield(self._cancel(task.task_id))
            raise

    async def _stored_plans(self) -> list[Any]:
        """The node plans in the run-store database (cached briefly); none when it cannot be read."""
        read_at, plans = self._plans
        now = asyncio.get_running_loop().time()
        if read_at and now - read_at < PLANS_CACHE_SECONDS:
            return plans
        from backend.core.pipeline.compute.node_store import get_node_store

        try:
            store = get_node_store()
            plans = []
            for node in await store.nodes():
                found = await store.get(node.id)
                if found is not None:
                    plans.append((found[0], found[1]))
        except Exception as exc:  # noqa: BLE001 - placement goes on with live units only
            logger.warning("Could not read the compute node plans: %s", exc)
            plans = []
        self._plans = (now, plans)
        return plans

    async def _unit_lost(self, unit_id: str) -> bool:
        from backend.core.pipeline.engine.placement import UNIT_HEARTBEAT_LOST_SECONDS

        if self.store is None:
            return False
        now = datetime.now().timestamp()
        for beat in await self.store.list_worker_heartbeats():
            if (beat.metadata or {}).get("unit_id") == unit_id:
                return now - beat.last_seen.timestamp() >= UNIT_HEARTBEAT_LOST_SECONDS
        return True

    async def _wait(
        self, node_type: str, task: OrchestrationTask, job: Any, unit_id: str | None = None
    ) -> OrchestrationTask:
        waited = self._wait_for(node_type, job, task.task_id, unit_id)
        try:
            if self.timeout_seconds:
                return await asyncio.wait_for(waited, self.timeout_seconds)
            return await waited
        except TimeoutError:
            await self._cancel(task.task_id)
            raise RemoteNodeError(
                f"{node_type} node did not finish within {self.timeout_seconds}s (task {task.task_id})"
            ) from None
        except RemoteNodeError:
            await self._cancel(task.task_id)
            raise
        except asyncio.CancelledError:
            await asyncio.shield(self._cancel(task.task_id))
            raise

    async def _wait_for(
        self, node_type: str, job: Any, task_id: UUID, unit_id: str | None = None
    ) -> OrchestrationTask:
        """The task once it is finished, while running on an unregistered worker (registration required), or while
        its unit has stopped reporting (it is then placed again)."""
        checked = asyncio.get_running_loop().time()
        while True:
            if self.store is None:
                raise RuntimeError("The shared-memory dispatcher is not started")
            task = await self.store.load_task(task_id)
            if task is not None and task.state in TERMINAL_STATES:
                return task
            if task is not None:
                self._check_progress(node_type, job, task, task.state == TaskState.RUNNING)
            if (
                task is not None
                and task.state == TaskState.RUNNING
                and settings.COMPUTE_REQUIRE_REGISTRATION
                and not await self._is_registered_worker(task.assigned_worker)
            ):
                return task
            now = asyncio.get_running_loop().time()
            if unit_id is not None and task is not None and now - checked >= PLACEMENT_RETRY_SECONDS:
                checked = now
                if await self._unit_lost(unit_id):
                    return task
            await asyncio.sleep(self.poll_interval_seconds)

    async def _is_registered_worker(self, worker_id: str | None) -> bool:
        """Whether the worker's heartbeat names an active registration of its machine. A heartbeat can be forged by
        a Redis writer, so this only takes work back early; the signed result is the real check."""
        if worker_id in self._registered_workers:
            return True
        if self.store is None:
            return False
        from backend.core.pipeline.compute.join import REGISTRATION_KEY
        from backend.core.pipeline.compute.registration_store import get_registration_store

        beat = next((b for b in await self.store.list_worker_heartbeats() if b.worker_id == worker_id), None)
        hashed = (beat.metadata or {}).get(REGISTRATION_KEY) if beat is not None else None
        if not isinstance(hashed, str) or beat is None:
            return False
        if await get_registration_store().active_key(hashed, beat.machine_id) is None:
            return False
        self._registered_workers.add(str(worker_id))
        return True

    async def _cancel(self, task_id: UUID) -> None:
        try:
            if self.coordinator is not None:
                await self.coordinator.cancel_task(task_id)
            elif self.store is not None:
                await self.store.cancel_task(task_id)
        except Exception:
            logger.exception("Failed to cancel shared-memory task %s", task_id)

    def _seen_progress(self, job_id: str) -> None:
        if job_id in self._jobs:
            self._progress_at[job_id] = asyncio.get_running_loop().time()

    async def _apply_stage_event(self, event: dict[str, Any]) -> None:
        """A worker's step progress: update the API's job, then report it like a local step would."""
        from backend.core.pipeline.engine.connections import manager
        from backend.core.pipeline.engine.handlers import base_handler

        job_id, data = str(event.get("job_id")), event.get("data") or {}
        self._seen_progress(job_id)
        job = self._jobs.get(job_id)
        if job is not None:
            _apply_stage_status(job, event.get("stage_status"), event.get("series"))
        execution_id, node_id = event.get("execution_id"), event.get("node_id")
        reporter = base_handler.stage_reporter
        # A worker in this same process installs its publisher as the reporter; calling it would loop.
        if reporter is not None and execution_id and not isinstance(getattr(reporter, "__self__", None),
                                                                     RedisProgressPublisher):
            await reporter(execution_id, node_id, job_id, data)
        else:
            await manager.notify_job_update(job_id, {"status": "running", **data})

    async def _forward_progress(self) -> None:
        """Relay worker progress messages to this process's WebSocket clients."""
        from backend.core.pipeline.engine.connections import manager

        while True:
            if self.store is None:
                raise RuntimeError("The shared-memory dispatcher is not started")
            pubsub = self.store.redis.pubsub()
            try:
                await pubsub.subscribe(PROGRESS_CHANNEL)
                async for message in pubsub.listen():
                    if message.get("type") != "message":
                        continue
                    try:
                        event = json.loads(message["data"])
                        if event.get("kind") == "stage":
                            await self._apply_stage_event(event.get("data") or {})
                        elif event.get("kind") == "broadcast":
                            await manager.broadcast_to_all_clients(event.get("data") or {})
                        elif event.get("kind") == "execution":
                            await manager.notify_execution_update(event["id"], event.get("data") or {})
                        else:
                            self._seen_progress(str(event["id"]))
                            await manager.notify_job_update(event["id"], event.get("data") or {})
                    except Exception:
                        logger.exception("Bad progress message: %r", message.get("data"))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Progress relay lost its Redis subscription; retrying")
                await asyncio.sleep(2)
            finally:
                try:
                    await pubsub.aclose()
                except Exception:
                    logger.debug("Could not close the progress subscription", exc_info=True)


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


class RedisProgressPublisher:
    """
    Stands in for the WebSocket manager inside a worker: publishes handler
    progress to Redis for the API to forward. Uses a synchronous client so it
    works from any thread or event loop.
    """

    def __init__(self, redis_url: str | None = None) -> None:
        from redis import Redis

        self.redis = Redis.from_url(redis_url or settings.REDIS_URL, decode_responses=True)

    def _publish(self, kind: str, target_id: str, data: dict[str, Any]) -> None:
        try:
            self.redis.publish(
                PROGRESS_CHANNEL,
                json.dumps({"kind": kind, "id": str(target_id), "data": to_json_safe(data)}),
            )
        except Exception:
            logger.warning("Could not publish progress for %s %s", kind, target_id, exc_info=True)

    async def notify_job_update(self, job_id: str, data: dict[str, Any]) -> None:
        self._publish("job", job_id, data)

    async def notify_execution_update(self, execution_id: str, data: dict[str, Any]) -> None:
        self._publish("execution", execution_id, data)

    async def broadcast_to_all_clients(self, data: dict[str, Any]) -> None:
        self._publish("broadcast", "*", data)

    async def stage_report(self, execution_id: str, node_id: str | None, job_id: str, data: dict[str, Any]) -> None:
        """base_handler.stage_reporter in a worker: the step's progress plus its job's live status and series."""
        meta = getattr(_running_jobs.get(job_id), "metadata", None) or {}
        self._publish("stage", job_id, {
            "execution_id": execution_id, "node_id": node_id, "job_id": job_id, "data": data,
            "stage_status": meta.get("stage_status"), "series": list(meta.get(METRIC_SERIES_KEY) or []),
        })


def _stop_thread_of(job: Any, thread: asyncio.Future[Any], key: str) -> None:
    """The task was cancelled while the step's thread runs: a thread cannot be killed, so ask it to stop. The stop
    request is recorded in this worker (the API clears its own copy when the run ends, which a worker must not
    miss) and kept until the thread has ended (ISS-0214)."""
    from backend.core.pipeline.engine.control import controls, node_key, step_scope

    execution_id, node_id = step_scope(getattr(job, "execution_id", None), getattr(job, "node_id", None), job.job_id)
    scope = node_key(execution_id, node_id)
    controls.apply(scope, "stop")

    def acknowledged(_done: asyncio.Future[Any]) -> None:
        if not _done.cancelled():
            _done.exception()  # read, so a step that failed after the cancel is not reported as never retrieved
        _running_jobs.pop(key, None)
        controls.clear_prefix(scope)
        logger.info("Cancelled step %s ended on this worker", scope)

    thread.add_done_callback(acknowledged)


def _run_handler_in_own_loop(execute: Callable[[Any], Any], job: Any) -> Any:
    """Run a (possibly async) handler to completion in the calling thread."""
    output = execute(job)
    if inspect.isawaitable(output):
        return asyncio.run(_await(output))
    return output


async def _await(awaitable: Awaitable[Any]) -> Any:
    return await awaitable


class NodeTaskError(RuntimeError):
    """A node failed on this worker; ``partial_result`` carries the job (placement, peaks, chart) back to the API."""

    def __init__(self, message: str, partial_result: dict[str, Any]) -> None:
        super().__init__(message)
        self.partial_result = partial_result


def make_node_task_handler(
    handlers: dict[str, Any],
    machine_id: str | None = None,
    worker_id: str | None = None,
    unit_id: str | None = None,
    store_of: Callable[[], Any] | None = None,
) -> Callable[[OrchestrationTask], Awaitable[dict[str, Any]]]:
    """Worker task handler that runs a pipeline node with its stage handler (metered as ``machine_id`` and, for a
    node agent's worker, ``unit_id``). A task of a multi-node step first meets the gang's other ranks through the
    worker's store (``store_of``; gang.py)."""

    async def run_node(task: OrchestrationTask) -> dict[str, Any]:
        node_type = task.payload.get("node_type")
        handler = handlers.get(node_type) if isinstance(node_type, str) else None
        if handler is None:
            raise LookupError(f"This worker has no handler for node type {node_type!r}")
        job = deserialize_job(task.payload.get("job") or {})
        member = GangMember.from_payload(task.payload)
        if member is not None:
            store = store_of() if store_of else None
            if store is None:
                raise GangError("this worker has no store to meet the other ranks of a multi-node step")
            address, port = await gang_rendezvous(store.redis, member, store.redis_url)
            apply_rank(job, member, address, port)
            logger.info("Task %s runs rank %d of %d (master %s:%d)", task.task_id, member.rank, member.size,
                        address, port)
        from backend.core.pipeline.compute.metering import with_metering
        from backend.core.platform.storage.step_artifacts import ATTEMPT_KEY, with_artifacts

        if task.lease_token and isinstance(getattr(job, "metadata", None), dict):
            job.metadata[ATTEMPT_KEY] = task.lease_token[:12]
        execute = with_metering(
            with_artifacts(with_secrets(with_hub_models(getattr(handler, "execute", handler)))), machine_id, worker_id, unit_id
        )
        key = str(getattr(job, "job_id", ""))
        _running_jobs[key] = job
        thread = asyncio.ensure_future(asyncio.to_thread(_run_handler_in_own_loop, execute, job))
        try:
            result = await asyncio.shield(thread)  # a cancelled task must not orphan the thread (ISS-0214)
        except asyncio.CancelledError:
            _stop_thread_of(job, thread, key)
            raise
        except Exception as exc:  # boundary: the failure goes back to the API with what the step recorded
            raise NodeTaskError(str(exc), {"job": serialize_job(job)}) from exc
        finally:
            if thread.done():
                _running_jobs.pop(key, None)
        return {"result": to_json_safe(result), "job": serialize_job(job)}

    return run_node


def build_pipeline_worker(
    store: SharedMemoryStore | None = None,
    worker_id: str | None = None,
    handlers: dict[str, Any] | None = None,
    publish_progress: bool = True,
    join_token: str | None = None,
    machine_id: str | None = None,
    pools: list[str] | None = None,
    gpus: list[int] | None = None,
    unit_id: str | None = None,
) -> SharedMemoryWorker:
    """Create a worker that executes pipeline nodes; ``join_token`` is a one-time machine registration token.
    ``machine_id``, ``pools``, ``gpus`` and ``unit_id`` describe where it runs (D23; see ``SharedMemoryWorker``)."""
    if handlers is None:
        from backend.core.pipeline.engine.handlers.registry import build_node_handlers

        handlers = build_node_handlers()

    # Pause/stop requests made through the API reach this process via Redis.
    from backend.core.pipeline.engine.control import controls

    if store is not None and getattr(store, "redis_url", None):
        controls.enable_redis(store.redis_url)
    else:
        from backend.core.platform.config import settings as _settings

        controls.enable_redis(_settings.REDIS_URL)

    if publish_progress:
        # Handlers report progress through base_handler's module-level
        # `manager`; in a worker there are no WebSocket clients, so send it
        # to Redis for the API to forward instead.
        from backend.core.pipeline.engine.handlers import base_handler

        publisher = RedisProgressPublisher(store.redis_url if store else None)
        base_handler.manager = publisher
        # Step progress goes out as "stage" events, which the API applies to its job (ISS-0040).
        base_handler.stage_reporter = publisher.stage_report

    worker = SharedMemoryWorker(
        store=store,
        worker_id=worker_id,
        machine_id=machine_id,
        lease_timeout_seconds=settings.SHARED_MEMORY_LEASE_SECONDS,
        join_token=join_token,
        pools=pools,
        gpus=gpus,
        unit_id=unit_id,
    )
    handler = make_node_task_handler(handlers, worker.machine_id, worker.worker_id, unit_id, lambda: worker.store)
    worker.register_handler(NODE_TASK_NAME, handler)
    return worker


class _NoClients:
    """Stands in for the WebSocket manager in a process that has no way to send live progress to the API."""

    async def broadcast_to_all_clients(self, message: dict[str, Any]) -> None:
        logger.debug("Not sent to the API from here: %s", message.get("type"))

    async def notify_job_update(self, job_id: str, data: dict[str, Any]) -> None:
        logger.debug("Not sent to the API from here: job %s %s", job_id, data.get("status"))


def run_serialized_node(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one step from its payload (``node_type`` and ``serialize_job``) in this process, for an execution backend that
    starts a process per step (Ray): rebuild the job and run its stage handler, as a shared-memory worker does.

    Returns ``result`` and ``job``, or ``error`` and ``job`` for a step that failed: an exception would reach the API as
    the backend's own wrapper around a traceback (ISS-0651)."""
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.pipeline.engine.handlers.registry import build_node_handlers

    base_handler.manager = _NoClients()
    handler = make_node_task_handler(build_node_handlers())

    async def run() -> dict[str, Any]:
        return await handler(OrchestrationTask(name=NODE_TASK_NAME, payload=payload))

    try:
        return asyncio.run(run())
    except NodeTaskError as exc:
        return {"error": str(exc), **exc.partial_result}
