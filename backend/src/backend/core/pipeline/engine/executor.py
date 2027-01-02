# app/core/pipeline/engine/executor.py
"""Pipeline executor: runs a pipeline's nodes in dependency order with scheduling, retries, pause and stop."""

import asyncio
import inspect
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from backend.common.enums import ExecutionEvent, ExecutionStatus, NodeStatus
from backend.core.engines.runs.models import Pipeline, PipelineNode, ResourceAvailability, SchedulingContext
from backend.core.pipeline.compute.metering import METERING_KEYS
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.pipeline.engine.crash_resume import CRASH_RESUMES_KEY, RESUME_FIELD, checkpoint_resume_dir
from backend.core.pipeline.engine.quotas import QuotaGate, get_quota_gate
from backend.core.pipeline.engine.repeat import Failure, Repeats
from backend.core.pipeline.engine.rerun import REUSED_KEY
from backend.core.pipeline.engine.scheduler import WAITING_STEPS
from backend.core.pipeline.engine.shared_inputs import share_inputs
from backend.core.platform.config import settings

from . import gates
from .control import PAUSED, STOPPED, controls, execution_key, node_key
from .retry_handler import RetryHandler
from .scheduler import FIFOScheduler, PipelineScheduler
from .state_manager import PipelineStateManager

logger = logging.getLogger(__name__)

# How often a run looks again at its waiting steps while none of its running ones ends.
LOOK_AGAIN_SECONDS = 1.0


def _normalize_resource_availability(raw: Any) -> ResourceAvailability:
    """
    Accept whatever the resource manager returns and produce a
    ResourceAvailability instance.

    - Already a ResourceAvailability   → return as-is.
    - dict with "cpu"/"memory"/...      → coerce to ResourceAvailability.
    - dict with "memory_gb"             → map to "memory".
    - None / anything else              → zeroed instance.
    """
    if isinstance(raw, ResourceAvailability):
        return raw
    if isinstance(raw, dict):
        return ResourceAvailability(
            cpu=raw.get("cpu") or 0.0,
            memory=raw.get("memory") or raw.get("memory_gb") or 0.0,
            gpu=raw.get("gpu") or 0.0,
            disk=raw.get("disk") or 0.0,
        )
    return ResourceAvailability()


class NodeJobProxy:
    """
    Job stand-in for pipeline nodes that have no attached BaseJob.

    Defined at module level (not inside the executor) so remote workers can
    rebuild it from its serialized fields.
    """

    def __init__(
        self,
        job_id: Any,
        execution_id: Any,
        pipeline_id: Any,
        node_id: Any,
        config: Any = None,
        metadata: Any = None,
        status: Any = NodeStatus.PENDING,
        progress: float = 0,
        result: Any = None,
        error: Any = None,
    ) -> None:
        self.job_id = job_id
        self.execution_id = execution_id
        self.pipeline_id = pipeline_id
        self.node_id = node_id
        self.status = status
        self.progress = progress
        self.config = config if config is not None else {}
        self.result = result
        self.error = error
        self.metadata = metadata if metadata is not None else {}

    def update_progress(self, progress: float) -> None:
        self.progress = progress

    def mark_started(self) -> None:
        self.status = NodeStatus.RUNNING

    def mark_completed(self, result: Any) -> None:
        self.status = NodeStatus.COMPLETED
        self.result = result
        self.progress = 100

    def mark_failed(self, error: Any) -> None:
        self.status = NodeStatus.FAILED
        self.error = error

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "execution_id": self.execution_id,
            "pipeline_id": self.pipeline_id,
            "node_id": self.node_id,
            "status": getattr(self.status, "value", self.status),
            "progress": self.progress,
            "config": self.config,
            "result": self.result,
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeJobProxy":
        data = dict(data)
        status = data.pop("status", NodeStatus.PENDING.value)
        try:
            data["status"] = NodeStatus(status)
        except ValueError:
            data["status"] = NodeStatus.PENDING
        return cls(**data)


def _can_resume(node: PipelineNode) -> bool:
    """Whether the step's job continues from a checkpoint when queued again (``resume_from``, as on crash resume)."""
    config = getattr(node.job, "config", None)
    return config is not None and hasattr(config, RESUME_FIELD)


class PipelineExecutor:
    """
    Orchestrates pipeline execution following the Command pattern
    """

    def __init__(
        self,
        state_manager: PipelineStateManager,
        scheduler: PipelineScheduler | None = None,
        retry_handler: RetryHandler | None = None,
        resource_provider: Callable[[], Any] | None = None,
        resource_wait_seconds: float = 60.0,
        quota_gate: QuotaGate | None = None,
    ) -> None:
        self.state_manager = state_manager
        # Re-reads free CPU/memory while a ready node is blocked on resources.
        self.resource_provider = resource_provider
        self.resource_wait_seconds = resource_wait_seconds
        self.scheduler = scheduler or PipelineScheduler(FIFOScheduler())
        self.retry_handler = retry_handler or RetryHandler()
        self._event_handlers: dict[ExecutionEvent, list[Callable[..., Any]]] = {
            event: [] for event in ExecutionEvent
        }
        self._running_pipelines: dict[UUID, asyncio.Task[Any]] = {}
        self._node_tasks: dict[tuple[Any, ...], asyncio.Task[Any]] = {}   # (execution_id, node_id) -> task
        self._stopped_nodes: set[tuple[Any, ...]] = set()                 # (execution_id, node_id) stopped by user
        self._preempted: set[tuple[Any, ...]] = set()                     # (execution_id, node_id) stopped to make room
        self._running_steps: dict[tuple[Any, ...], PipelineNode] = {}      # (execution_id, node_id) -> its node
        self._preempt_timers: dict[tuple[Any, ...], asyncio.TimerHandle] = {}  # end of a preempted step's grace
        self.quota_gate = quota_gate or get_quota_gate()
        self.quota_gate.preemptor = self.preempt_node
        self._node_handlers: dict[str, Callable[..., Any]] = {}
        # Optional remote executor (e.g. shared-memory Redis workers). When
        # set, nodes are dispatched to it instead of running in-process.
        self._node_dispatcher: Any = None
        self._preflight: Callable[[Any], Any] | None = None

    # ------------------------------------------------------------------
    # Event registration (unchanged)
    # ------------------------------------------------------------------

    def on(self, event: ExecutionEvent) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(handler: Callable[..., Any]) -> Callable[..., Any]:
            self._event_handlers[event].append(handler)
            logger.debug(f"Registered handler for event: {event.value}")
            return handler
        return decorator

    def register_handler(self, event: ExecutionEvent, handler: Callable[..., Any]) -> "PipelineExecutor":
        self._event_handlers[event].append(handler)
        logger.debug(f"Registered handler for event: {event.value}")
        return self

    def once(self, event: ExecutionEvent) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(handler: Callable[..., Any]) -> Callable[..., Any]:
            async def wrapper(data: Any) -> None:
                if inspect.iscoroutinefunction(handler):
                    await handler(data)
                else:
                    handler(data)
                if wrapper in self._event_handlers[event]:
                    self._event_handlers[event].remove(wrapper)

            self._event_handlers[event].append(wrapper)
            return handler
        return decorator

    def remove_handler(self, event: ExecutionEvent, handler: Callable[..., Any]) -> bool:
        if handler in self._event_handlers[event]:
            self._event_handlers[event].remove(handler)
            logger.debug(f"Removed handler for event: {event.value}")
            return True
        return False

    def clear_handlers(self, event: ExecutionEvent | None = None) -> None:
        if event:
            self._event_handlers[event].clear()
        else:
            for e in ExecutionEvent:
                self._event_handlers[e].clear()

    async def _emit_event(self, event: ExecutionEvent, data: dict[str, Any]) -> None:
        handlers = self._event_handlers.get(event, [])
        if not handlers:
            return
        for handler in handlers:
            try:
                if inspect.iscoroutinefunction(handler):
                    await handler(data)
                else:
                    handler(data)
            except Exception as e:
                logger.error(
                    f"Error in event handler for {event.value}: {e}",
                    exc_info=True,
                )

    def set_node_dispatcher(self, dispatcher: Any) -> "PipelineExecutor":
        """
        Route node execution through a remote dispatcher.

        The dispatcher must provide ``async dispatch(node_type, job)`` and
        return the handler's result. Pass ``None`` to run nodes in-process.
        """
        self._node_dispatcher = dispatcher
        return self

    def set_preflight(self, check: Callable[[Any], Any] | None) -> "PipelineExecutor":
        """A check awaited before a step is handed to the remote dispatcher (a local handler wraps its own check): it
        raises to refuse the step, e.g. a model whose inputs changed in a breaking way (D22 §6.4)."""
        self._preflight = check
        return self

    def register_node_handler(self, node_type: str, handler: Callable[..., Any]) -> "PipelineExecutor":
        self._node_handlers[node_type] = handler
        logger.info(f"Registered handler for node type: {node_type}")
        return self

    # ------------------------------------------------------------------
    # Main execution
    # ------------------------------------------------------------------

    async def execute_pipeline(
        self,
        pipeline: Pipeline,
        execution_id: UUID,
        resource_availability: Any,
    ) -> dict[str, Any]:
        """Execute pipeline asynchronously."""

        # Normalize to ResourceAvailability — accepts dict, object, None.
        resource_availability = _normalize_resource_availability(resource_availability)
        # Steps that run on workers need memory free there, not here (ISS-0721).
        workers = getattr(self._node_dispatcher, "available_resources", None)
        read_resources = workers or self.resource_provider
        if workers is not None:
            resource_availability = _normalize_resource_availability(await workers())

        task = asyncio.current_task()
        if task:
            self._running_pipelines[execution_id] = task

        running: dict[str, asyncio.Task[Any]] = {}  # the steps that run now, by node id
        try:
            logger.info(f"Starting pipeline execution: {pipeline.name} (ID: {execution_id})")

            await self._emit_event(ExecutionEvent.PIPELINE_STARTED, {
                "pipeline_id": pipeline.id,
                "execution_id": execution_id,
                "pipeline_name": pipeline.name,
            })

            await self.state_manager.save_state(execution_id, pipeline)

            completed_nodes: list[str] = []
            failed_nodes: list[str] = []
            node_results: dict[str, Any] = {}

            for node_id, node in pipeline.nodes.items():  # steps re-used from an earlier run (ISS-0256)
                reused = node.metadata.get(REUSED_KEY)
                if isinstance(reused, dict):
                    output = {**(reused.get("outputs") or {}), "summary": reused.get("summary"),
                              "artifacts": reused.get("artifacts") or {}, "reused_from": reused.get("execution_id")}
                    node.status = NodeStatus.COMPLETED
                    node.metadata["output"] = output
                    completed_nodes.append(node_id)
                    node_results[node_id] = output

            repeats = Repeats(pipeline) if pipeline.repeats else None
            blocked_since: float | None = None

            pause_announced = False
            skipped_nodes: list[str] = []
            while len(completed_nodes) + len(failed_nodes) + len(skipped_nodes) < len(pipeline.nodes):
                # A step that ended makes the steps that waited for it ready, whatever else still runs (ISS-0716).
                ended = [node_id for node_id, step_task in running.items() if step_task.done()]
                for node_id in ended:
                    step_task = running.pop(node_id)
                    self._forget_step(execution_id, node_id)
                    await self._record_ended(pipeline, execution_id, node_id, step_task, completed_nodes, failed_nodes,
                                             node_results)
                if ended:
                    if repeats:  # before anything else looks: the steps after a group wait for its next round
                        await self._advance_repeats(repeats, pipeline, execution_id, completed_nodes, failed_nodes,
                                                    skipped_nodes, node_results)
                    await self.state_manager.save_state(execution_id, pipeline)
                    if read_resources:  # what is free is not what it was when these steps started
                        resource_availability = _normalize_resource_availability(await read_resources())
                    continue

                # Paused pipeline: running steps carry on (or pause themselves,
                # if they support it); no new step starts until resumed.
                if controls.execution_paused(execution_id):
                    if not pause_announced:
                        pause_announced = True
                        await self._emit_event(ExecutionEvent.PIPELINE_PAUSED, {
                            "pipeline_id": pipeline.id,
                            "execution_id": execution_id,
                        })
                    await self._wait_for_a_step(running)
                    continue
                if pause_announced:
                    pause_announced = False
                    await self._emit_event(ExecutionEvent.PIPELINE_RESUMED, {
                        "pipeline_id": pipeline.id,
                        "execution_id": execution_id,
                    })

                # Steps stopped before they started are skipped.
                for node_id, node in pipeline.nodes.items():
                    if (node_id not in completed_nodes and node_id not in failed_nodes
                            and node_id not in running
                            and controls.node_state(execution_id, node_id) == STOPPED):
                        await self._mark_node_stopped(pipeline, execution_id, node_id)
                        failed_nodes.append(node_id)
                        node_results[node_id] = {"error": node.error, "stopped": True}

                await self._skip_gated(pipeline, execution_id, completed_nodes, failed_nodes, skipped_nodes, node_results,
                                       waiting=repeats.waiting() if repeats else set())
                # A round that ended with skipped steps: its next steps are judged for themselves first.
                if repeats and await self._advance_repeats(repeats, pipeline, execution_id, completed_nodes,
                                                           failed_nodes, skipped_nodes, node_results):
                    continue
                if len(completed_nodes) + len(failed_nodes) + len(skipped_nodes) >= len(pipeline.nodes):
                    break

                context = SchedulingContext(
                    pipeline=pipeline,
                    completed_nodes=completed_nodes,
                    failed_nodes=failed_nodes,
                    running_nodes=list(running),
                    resource_availability=resource_availability,   # now a ResourceAvailability
                    node_results=node_results,
                )

                # A running step between two attempts looks ready to the scheduler.
                nodes_to_execute = [n for n in self.scheduler.schedule_pipeline(pipeline, context) if n not in running]
                # Steps paused before they started wait.
                held = [n for n in nodes_to_execute if controls.node_state(execution_id, n) == PAUSED]
                if held:
                    nodes_to_execute = [n for n in nodes_to_execute if n not in held]
                    if not nodes_to_execute:
                        await self._wait_for_a_step(running)
                        continue

                if not nodes_to_execute:
                    blocked = [n for n in self.scheduler.get_ready_nodes(pipeline, context) if n not in running]
                    if running:
                        await self._wait_for_a_step(running)
                        if blocked and read_resources:  # what is free may have changed for the steps waiting
                            resource_availability = _normalize_resource_availability(await read_resources())
                        continue
                    if not blocked:
                        break
                    # Ready nodes exist but none fits in the free resources.
                    # Wait for resources to free up, then fail them with a
                    # clear reason instead of reporting a silent success.
                    loop = asyncio.get_running_loop()
                    blocked_since = blocked_since or loop.time()
                    if read_resources and loop.time() - blocked_since < self.resource_wait_seconds:
                        self._preempt_for_resources(execution_id, pipeline, blocked)
                        await asyncio.sleep(min(5.0, self.resource_wait_seconds))
                        resource_availability = _normalize_resource_availability(await read_resources())
                        continue
                    for node_id in blocked:
                        await self._fail_blocked_node(pipeline, execution_id, node_id, resource_availability)
                        failed_nodes.append(node_id)
                        node_results[node_id] = {"error": pipeline.nodes[node_id].error}
                    continue
                blocked_since = None

                if self._node_dispatcher is None:  # steps run here: at most PIPELINE_WORKERS at once, over all runs
                    waiting = [n for n in nodes_to_execute if pipeline.nodes[n].type.value in WAITING_STEPS]
                    nodes_to_execute = waiting + [n for n in nodes_to_execute if n not in waiting][: self._free_slots()]
                    if not nodes_to_execute:
                        await self._wait_for_a_step(running)
                        continue

                nodes_to_execute, queued = await self._admit_by_quota(
                    pipeline, execution_id, nodes_to_execute, failed_nodes, node_results
                )
                if not nodes_to_execute:
                    if queued or not running:
                        await self._wait_for_a_step(running)
                    continue

                for node_id in nodes_to_execute:
                    node = pipeline.nodes[node_id]
                    exec_task = asyncio.create_task(self._execute_node(node, execution_id, pipeline))
                    self._node_tasks[(execution_id, node_id)] = exec_task
                    self._running_steps[(execution_id, node_id)] = node
                    running[node_id] = exec_task
                await self._wait_for_a_step(running)

            final_status = (
                ExecutionStatus.COMPLETED if not failed_nodes else ExecutionStatus.FAILED
            )
            for result_key in skipped_nodes:
                node_results.setdefault(result_key, {"skipped": True})

            await self._emit_event(ExecutionEvent.PIPELINE_COMPLETED, {
                "pipeline_id": pipeline.id,
                "execution_id": execution_id,
                "status": final_status.value,
                "completed_nodes": completed_nodes,
                "failed_nodes": failed_nodes,
                "node_results": node_results,
            })

            return {
                "execution_id": execution_id,
                "status": final_status.value,
                "completed_nodes": completed_nodes,
                "failed_nodes": failed_nodes,
                "skipped_nodes": skipped_nodes,
                "node_results": node_results,
                "total_nodes": len(pipeline.nodes),
            }

        except asyncio.CancelledError:
            await self._cancel_steps(execution_id, running)
            now = datetime.now(UTC)
            for node in pipeline.nodes.values():
                if node.status in (NodeStatus.RUNNING, NodeStatus.PENDING, NodeStatus.RETRYING):
                    node.status = NodeStatus.CANCELLED
                    node.error = node.error or "Pipeline stopped by the user"
                    node.end_time = now
            await self._emit_event(ExecutionEvent.PIPELINE_FAILED, {
                "pipeline_id": pipeline.id,
                "execution_id": execution_id,
                "error": "Pipeline stopped by the user",
                "cancelled": True,
            })
            raise

        except Exception as e:
            logger.exception(f"Pipeline execution failed: {e}")
            await self._emit_event(ExecutionEvent.PIPELINE_FAILED, {
                "pipeline_id": pipeline.id,
                "execution_id": execution_id,
                "error": str(e),
            })
            raise

        finally:
            await self._cancel_steps(execution_id, running)
            if execution_id in self._running_pipelines:
                del self._running_pipelines[execution_id]
            controls.clear_prefix(execution_key(execution_id))
            controls.clear_prefix(f"node:{execution_id}:", keep_stops=True)  # run ids are never used again

    def _free_slots(self) -> int:
        """How many more steps this process may start (ISS-0194). A paused step does not count, or a paused run would
        keep every other one waiting."""
        busy = sum(
            1
            for (execution_id, node_id), node in self._running_steps.items()
            if node.type.value not in WAITING_STEPS
            and not controls.execution_paused(execution_id) and controls.node_state(execution_id, node_id) != PAUSED
        )
        return max(0, max(1, settings.PIPELINE_WORKERS) - busy)

    @staticmethod
    async def _wait_for_a_step(running: dict[str, asyncio.Task[Any]]) -> None:
        """Until a running step ends, at most ``LOOK_AGAIN_SECONDS``: a pause, a stop or a quota may change meanwhile."""
        if running:
            await asyncio.wait(running.values(), timeout=LOOK_AGAIN_SECONDS, return_when=asyncio.FIRST_COMPLETED)
        else:
            await asyncio.sleep(LOOK_AGAIN_SECONDS)

    def _forget_step(self, execution_id: UUID, node_id: str) -> None:
        """The step no longer runs: drop its task, its preemption timer and its quota."""
        self._node_tasks.pop((execution_id, node_id), None)
        self._running_steps.pop((execution_id, node_id), None)
        self._end_preempt_timer((execution_id, node_id))
        self.quota_gate.release(execution_id, node_id)

    async def _cancel_steps(self, execution_id: UUID, running: dict[str, asyncio.Task[Any]]) -> None:
        """Cancel the steps that still run and wait until they ended (the run was stopped or failed)."""
        for step_task in running.values():
            step_task.cancel()
        try:
            await asyncio.gather(*running.values(), return_exceptions=True)
        finally:
            for node_id in list(running):
                del running[node_id]
                self._forget_step(execution_id, node_id)

    async def _record_ended(
        self,
        pipeline: Pipeline,
        execution_id: UUID,
        node_id: str,
        step_task: asyncio.Task[Any],
        completed_nodes: list[str],
        failed_nodes: list[str],
        node_results: dict[str, Any],
    ) -> None:
        """Put a step that ended where it belongs: completed, failed, stopped by the user, or queued again after a
        preemption."""
        node = pipeline.nodes[node_id]
        key = (execution_id, node_id)
        error: BaseException | None = asyncio.CancelledError() if step_task.cancelled() else step_task.exception()

        if key in self._preempted:  # stopped to make room: queued again
            self._preempted.discard(key)
            self._requeue_preempted(node, execution_id)
            return

        # Stopped by the user: its task was cancelled, or it ended itself with an error after a stop request
        # (a step that stops cooperatively, e.g. a data job).
        stopped = key in self._stopped_nodes or controls.get(node_key(execution_id, node_id)) == STOPPED
        self._stopped_nodes.discard(key)
        if error is not None and (stopped or isinstance(error, asyncio.CancelledError)):
            await self._mark_node_stopped(pipeline, execution_id, node_id)
            failed_nodes.append(node_id)
            node_results[node_id] = {"error": node.error, "stopped": True}
            return

        job_id = (node.metadata or {}).get("job_id") or getattr(node.job, "job_id", None)
        event = {
            "pipeline_id": pipeline.id,
            "execution_id": execution_id,
            "node_id": node_id,
            "job_id": str(job_id) if job_id else None,
        }
        if error is not None:
            failed_nodes.append(node_id)
            node_results[node_id] = {"error": str(error)}
            await self._emit_event(ExecutionEvent.NODE_FAILED, {**event, "error": str(error)})
            return
        completed_nodes.append(node_id)
        node_results[node_id] = step_task.result()
        await self._emit_event(ExecutionEvent.NODE_COMPLETED, {**event, "result": node_results[node_id]})

    async def _skip_gated(
        self,
        pipeline: Pipeline,
        execution_id: UUID,
        completed_nodes: list[str],
        failed_nodes: list[str],
        skipped_nodes: list[str],
        node_results: dict[str, Any],
        *,
        waiting: set[str],
    ) -> None:
        """Skip every step whose ``run_if`` is false, and the steps that need a skipped step (D22 §4.7).

        Only steps whose dependencies all finished are judged; a skipped step is recorded as skipped, not failed."""
        by_ref: dict[str, Any] = {}
        for done in completed_nodes:
            result = node_results.get(done)
            by_ref[done] = by_ref[pipeline.nodes[done].name] = result if isinstance(result, dict) else {}
        changed = True
        while changed:
            changed = False
            for node_id, node in pipeline.nodes.items():
                if (node.status != NodeStatus.PENDING or node_id in skipped_nodes or node_id in failed_nodes
                        or node_id in waiting):
                    continue
                deps = pipeline.get_dependencies(node_id)
                reason = None
                if any(d in skipped_nodes for d in deps):
                    reason = "a step it needs was skipped"
                elif all(d in completed_nodes for d in deps) and (node.metadata or {}).get("run_if"):
                    expression = str(node.metadata["run_if"])
                    try:
                        holds, why = gates.evaluate(expression, by_ref)
                    except gates.GateError as exc:
                        node.error = str(exc)
                        node.status = NodeStatus.FAILED
                        node.end_time = datetime.now(UTC)
                        failed_nodes.append(node_id)
                        node_results[node_id] = {"error": node.error}
                        await self._emit_event(ExecutionEvent.NODE_FAILED, {
                            "pipeline_id": pipeline.id, "execution_id": execution_id,
                            "node_id": node_id, "job_id": None, "error": node.error,
                        })
                        changed = True
                        continue
                    if not holds:
                        reason = f"run_if {expression} is false ({why})"
                if reason is None:
                    continue
                node.status = NodeStatus.SKIPPED
                node.error = None
                node.metadata["skipped_reason"] = reason
                node.end_time = datetime.now(UTC)
                skipped_nodes.append(node_id)
                node_results[node_id] = {"skipped": True, "reason": reason}
                await self._emit_event(ExecutionEvent.NODE_SKIPPED, {
                    "pipeline_id": pipeline.id, "execution_id": execution_id,
                    "node_id": node_id, "job_id": None, "reason": reason,
                })
                changed = True

    async def _advance_repeats(
        self,
        repeats: Repeats,
        pipeline: Pipeline,
        execution_id: UUID,
        completed_nodes: list[str],
        failed_nodes: list[str],
        skipped_nodes: list[str],
        node_results: dict[str, Any],
    ) -> bool:
        """Start the next round of each repeat whose round finished, or end it (D29 §11). True when that changed
        the pipeline, so the loop looks at it again."""
        before = (len(pipeline.nodes), repeats.waiting())
        known = set(pipeline.nodes)
        failures = repeats.advance(completed_nodes, skipped_nodes, node_results)
        for repeat in pipeline.repeats:  # a pause or stop of the whole group holds for its new rounds
            state = controls.node_state(execution_id, repeat.id)
            if state in (PAUSED, STOPPED):
                for node_id in set(repeats.members(repeat.id)) - known:
                    controls.apply(node_key(execution_id, node_id), "pause" if state == PAUSED else "stop")
        for failure in failures:
            await self._fail_unmet(pipeline, execution_id, failure)
            if failure.node_id in completed_nodes:
                completed_nodes.remove(failure.node_id)
            if failure.node_id in skipped_nodes:
                skipped_nodes.remove(failure.node_id)
            failed_nodes.append(failure.node_id)
            node_results[failure.node_id] = {"error": failure.error}
        return before != (len(pipeline.nodes), repeats.waiting()) or bool(failures)

    async def _fail_unmet(self, pipeline: Pipeline, execution_id: UUID, failure: Failure) -> None:
        node = pipeline.nodes[failure.node_id]
        node.status = NodeStatus.FAILED
        node.error = failure.error
        await self._emit_event(ExecutionEvent.NODE_FAILED, {
            "pipeline_id": pipeline.id, "execution_id": execution_id, "node_id": node.id,
            "job_id": str(node.job.job_id) if node.job is not None else None, "error": node.error,
        })

    async def _mark_node_stopped(self, pipeline: Pipeline, execution_id: UUID, node_id: str) -> None:
        node = pipeline.nodes[node_id]
        node.status = NodeStatus.CANCELLED
        node.error = f"Step '{node.name}' was stopped by the user"
        node.end_time = datetime.now(UTC)
        job = node.job
        if job is not None and hasattr(job, "mark_cancelled"):
            try:
                job.mark_cancelled()
            except Exception:
                logger.debug("Could not mark job cancelled", exc_info=True)
        job_id = (node.metadata or {}).get("job_id") or getattr(job, "job_id", None)
        await self._emit_event(ExecutionEvent.NODE_FAILED, {
            "pipeline_id": pipeline.id,
            "execution_id": execution_id,
            "node_id": node_id,
            "job_id": str(job_id) if job_id else None,
            "error": node.error,
            "stopped": True,
        })

    def stop_node(self, execution_id: UUID, node_id: str, graceful: bool) -> bool:
        """
        Stop one step. A graceful step (e.g. data collection) is asked to
        wrap up and keep what it has; any other running step is cancelled.
        A step that has not started yet is skipped when its turn comes.
        """
        controls.apply(node_key(execution_id, node_id), "stop")
        # The user's stop is final, also for a step that was being preempted (it is not queued again).
        self._preempted.discard((execution_id, node_id))
        self._end_preempt_timer((execution_id, node_id))
        task = self._node_tasks.get((execution_id, node_id))
        if task is None or task.done() or graceful:
            return True
        self._stopped_nodes.add((execution_id, node_id))
        task.cancel()
        return True

    def preempt_node(self, execution_id: UUID, node_id: str) -> bool:
        """Make room for a more urgent step; this one is queued again (``_requeue_preempted``), unlike after
        ``stop_node``, which is final. False when the step is not running here.

        A step that can resume (its job has ``resume_from``: training) is asked to checkpoint and end, through the
        same control as a user's stop, which its trainer answers by saving a checkpoint; it has
        ``COMPUTE_PREEMPTION_GRACE_SECONDS`` to end before it is cancelled (ISS-0450). Any other step is cancelled at
        once, since it would start over anyway."""
        key = (execution_id, node_id)
        task = self._node_tasks.get(key)
        if task is None or task.done():
            return False
        if key in self._preempted:
            return True  # already asked; it is saving its checkpoint
        self._preempted.add(key)
        controls.apply(node_key(execution_id, node_id), "stop")
        node = self._running_steps.get(key)
        grace = settings.COMPUTE_PREEMPTION_GRACE_SECONDS
        if node is None or not _can_resume(node) or grace <= 0:
            task.cancel()
            return True
        node.metadata["queue_reason"] = "Preempted by a more urgent step: saving a checkpoint, then queued again"
        self._preempt_timers[key] = asyncio.get_running_loop().call_later(grace, self._end_grace, key)
        logger.info("Asked step %s to checkpoint and make room for a more urgent step (%ss)", node.name, grace)
        return True

    def _end_grace(self, key: tuple[Any, ...]) -> None:
        """The preempted step did not end within its grace: cancel it (it is queued again all the same)."""
        self._preempt_timers.pop(key, None)
        task = self._node_tasks.get(key)
        if key not in self._preempted or task is None or task.done():
            return
        node = self._running_steps.get(key)
        if node is not None:
            node.metadata["preempt_cancelled"] = True
        logger.warning("Preempted step %s did not end within its grace period; cancelling it",
                       node.name if node is not None else key)
        task.cancel()

    def _end_preempt_timer(self, key: tuple[Any, ...]) -> None:
        timer = self._preempt_timers.pop(key, None)
        if timer is not None:
            timer.cancel()

    def _requeue_preempted(self, node: PipelineNode, execution_id: UUID) -> None:
        """Put a preempted step back to pending; a training step continues from its latest checkpoint."""
        controls.clear_prefix(node_key(execution_id, node.id))  # the stop that ended the thread is not the user's
        node.status = NodeStatus.PENDING
        node.start_time = None
        node.end_time = None
        node.error = None
        node.metadata.pop("output", None)  # of a step that ended early on the preemption; not for downstream steps
        cancelled = bool(node.metadata.pop("preempt_cancelled", False))
        resume = None
        config = getattr(node.job, "config", None)
        if _can_resume(node):
            resume = checkpoint_resume_dir(config, None)
            if resume:
                setattr(config, RESUME_FIELD, resume)
        node.metadata.setdefault("preemptions", []).append(
            {"at": datetime.now(UTC).isoformat(), "resume_from": resume, "cancelled": cancelled}
        )
        node.metadata["queue_reason"] = (
            f"Preempted by a more urgent step; queued again{' to resume from its checkpoint' if resume else ''}"
        )
        logger.info("Step %s was preempted and is queued again (resume_from=%s)", node.name, resume)

    async def _admit_by_quota(
        self,
        pipeline: Pipeline,
        execution_id: UUID,
        candidates: list[str],
        failed_nodes: list[str],
        node_results: dict[str, Any],
    ) -> tuple[list[str], bool]:
        """The candidates the project quotas admit, and whether some wait (their reason is the node's
        ``queue_reason``); refused steps fail with the reason."""
        admitted: list[str] = []
        waiting = False
        for node_id in candidates:
            node = pipeline.nodes[node_id]
            if node.type.value in WAITING_STEPS:  # waiting for people uses nothing a quota limits
                admitted.append(node_id)
                continue
            verdict = await self.quota_gate.admit(execution_id, node, pipeline)
            if verdict.outcome == "admit":
                node.metadata.pop("queue_reason", None)
                admitted.append(node_id)
            elif verdict.outcome == "wait":
                node.metadata["queue_reason"] = verdict.reason
                waiting = True
            else:
                node.status = NodeStatus.FAILED
                node.error = verdict.reason
                logger.error("Step %s refused by quota: %s", node.name, verdict.reason)
                job_id = (node.metadata or {}).get("job_id") or getattr(node.job, "job_id", None)
                await self._emit_event(ExecutionEvent.NODE_FAILED, {
                    "pipeline_id": pipeline.id,
                    "execution_id": execution_id,
                    "node_id": node_id,
                    "job_id": str(job_id) if job_id else None,
                    "error": verdict.reason,
                })
                failed_nodes.append(node_id)
                node_results[node_id] = {"error": verdict.reason}
        return admitted, waiting

    def _preempt_for_resources(self, execution_id: UUID, pipeline: Pipeline, blocked: list[str]) -> None:
        """A ready step does not fit the free memory: stop lower-priority running steps that would free enough."""
        from .scheduler import node_requirements

        priority = self.quota_gate.priority_of(execution_id)
        if priority is None or not blocked:
            return
        needed = min(node_requirements(pipeline.nodes[n], pipeline)[1] for n in blocked)
        self.quota_gate.preempt(priority, project=None, memory_to_free=needed)

    def is_node_running(self, execution_id: UUID, node_id: str) -> bool:
        task = self._node_tasks.get((execution_id, node_id))
        return task is not None and not task.done()

    async def _fail_blocked_node(self, pipeline: Pipeline, execution_id: UUID, node_id: str,
                                 available: ResourceAvailability) -> None:
        from .scheduler import memory_estimate, node_requirements

        node = pipeline.nodes[node_id]
        cpu, memory = node_requirements(node, pipeline)
        basis = memory_estimate(node, pipeline).get("basis")
        node.status = NodeStatus.FAILED
        node.error = (
            f"Not enough free resources to start '{node.name}': needs {cpu:g} CPU and "
            f"{memory:g} GB free memory{f' (estimated from the {basis})' if basis else ''}, but only "
            f"{available.cpu:g} CPU and "
            f"{available.memory:.1f} GB are available. Free up memory or lower "
            f"the node's `memory_gb` resource."
        )
        logger.error(node.error)
        job_id = (node.metadata or {}).get("job_id") or getattr(node.job, "job_id", None)
        await self._emit_event(ExecutionEvent.NODE_FAILED, {
            "pipeline_id": pipeline.id,
            "execution_id": execution_id,
            "node_id": node_id,
            "job_id": str(job_id) if job_id else None,
            "error": node.error,
        })

    # ------------------------------------------------------------------
    # Node execution (unchanged)
    # ------------------------------------------------------------------

    async def _execute_node(
        self,
        node: PipelineNode,
        execution_id: UUID,
        pipeline: Pipeline,
    ) -> Any:
        node.status = NodeStatus.RUNNING
        node.start_time = datetime.now(UTC)

        job_id = (node.metadata or {}).get("job_id") or (
            getattr(node.job, "job_id", None) if node.job is not None else None
        )


        await self._emit_event(ExecutionEvent.NODE_STARTED, {
            "pipeline_id": pipeline.id,
            "execution_id": execution_id,
            "node_id": node.id,
            "job_id": str(job_id) if job_id else None,   
            "node_name": node.name,
            "node_type": node.type.value,
        })

        try:
            result = await self.retry_handler.execute_with_retry(
                func=self._run_node_task,
                args=(node, execution_id, pipeline),
                retry_config=node.config.retry_policy,
                should_retry=lambda: controls.node_state(execution_id, node.id) != STOPPED,
            )

            node.status = NodeStatus.COMPLETED
            node.end_time = datetime.now(UTC)
            node.metadata["output"] = result
            node.metadata["execution_time"] = (
                node.end_time - node.start_time
            ).total_seconds()

            return result

        except Exception as e:
            node.status = NodeStatus.FAILED
            node.error = str(e)
            node.end_time = datetime.now(UTC)
            raise

    async def _run_node_task(
        self,
        node: PipelineNode,
        execution_id: UUID,
        pipeline: Pipeline,
    ) -> Any:
        node_type = node.type.value

        if node_type not in self._node_handlers:
            raise ValueError(f"No handler registered for node type: {node_type}")

        handler = self._node_handlers[node_type]

        if node.job is not None:
            job = node.job
            job.execution_id = execution_id
            job.pipeline_id = pipeline.id
            job.node_id = node.id
            job.metadata.setdefault("node_config", node.config.parameters)
            job.metadata.setdefault("pipeline_id", str(pipeline.id))
            job.metadata.setdefault("execution_id", str(execution_id))
            job.metadata.setdefault("node_type", node_type)
            job.metadata.setdefault("node_name", node.name)
            # Fill this step's inputs from what upstream steps produced.
            wired = resolve_job_inputs(job, pipeline, node.id)
            if wired:
                job.metadata["resolved_inputs"] = wired
                logger.info("Step %s inputs: %s", node.name, wired)
            return await self._invoke_metered(node, node_type, handler, job)

        job = NodeJobProxy(
            job_id=execution_id,
            execution_id=execution_id,
            pipeline_id=pipeline.id,
            node_id=node.id,
            config=node.config.parameters,
            metadata={
                "node_config": node.config.parameters,
                "node_id": node.id,
                "pipeline_id": pipeline.id,
                "execution_id": execution_id,
                "node_type": node_type,
                "node_name": node.name,
            },
        )
        return await self._invoke_metered(node, node_type, handler, job)

    async def _invoke_metered(self, node: PipelineNode, node_type: str, handler: Callable[..., Any], job: Any) -> Any:
        """Run the handler, then keep where the step ran and its resource peaks on the node (ISS-0185, ISS-0091),
        also when it failed."""
        job_meta = getattr(job, "metadata", None)
        if isinstance(job_meta, dict):  # what the Placer reads when the step runs on shared workers (D23 §8.1)
            job_meta.setdefault("compute", dict((node.metadata or {}).get("compute") or {}))
            job_meta.setdefault("node_resources", dict(node.config.resources or {}))
        try:
            return await self._invoke_handler(node_type, handler, job)
        finally:
            meta = getattr(job, "metadata", None) or {}
            for key in (*METERING_KEYS, CRASH_RESUMES_KEY):
                if key in meta:
                    node.metadata[key] = meta[key]

    async def _invoke_handler(self, node_type: str, handler: Callable[..., Any], job: Any) -> Any:
        """Run a node's handler in-process, or hand it to the remote dispatcher."""
        if self._node_dispatcher is not None and node_type not in WAITING_STEPS:  # those wait here, on no worker
            if self._preflight is not None:
                await self._preflight(job)
            await share_inputs(job)  # a worker on another machine has none of this one's files
            return await self._node_dispatcher.dispatch(node_type, job)
        if inspect.iscoroutinefunction(handler):
            return await handler(job)
        return handler(job)

    async def _get_event_type(
        self, job_type: str, action: str = "complete", failed: bool = False
    ) -> ExecutionEvent:
        action_map = {
            "start": {k: ExecutionEvent.NODE_STARTED for k in (
                "data_collection", "preprocessing", "tokenization",
                "finetuning", "optimization", "deployment", "pipeline",
            )},
            "complete": {k: ExecutionEvent.NODE_COMPLETED for k in (
                "data_collection", "preprocessing", "tokenization",
                "finetuning", "optimization", "deployment", "pipeline",
            )},
            "fail": {k: ExecutionEvent.NODE_FAILED for k in (
                "data_collection", "preprocessing", "tokenization",
                "finetuning", "optimization", "deployment", "pipeline",
            )},
        }
        if failed:
            return action_map["fail"].get(job_type, ExecutionEvent.NODE_FAILED)
        return action_map.get(action, {}).get(job_type, ExecutionEvent.NODE_STARTED)

    def cancel_pipeline(self, execution_id: UUID) -> bool:
        if execution_id in self._running_pipelines:
            task = self._running_pipelines[execution_id]
            if not task.done():
                task.cancel()
                logger.info(f"Cancelled pipeline execution: {execution_id}")
                return True
        return False