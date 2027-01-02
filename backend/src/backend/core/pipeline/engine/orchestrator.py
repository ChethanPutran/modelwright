# backend/core/pipeline/engine/orchestrator.py
"""Pipeline orchestrator: turns pipeline requests into executions, tracks jobs and runs, and streams progress."""

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.exc import SQLAlchemyError

from backend.common.enums import ExecutionEvent, JobPriority, JobStatus, NodeStatus, NodeType
from backend.common.job_models import BaseJob
from backend.core.engines.runs.models import Pipeline, PipelineNode
from backend.core.pipeline.compute.metering import PEAK_KEY, PLACEMENT_KEY
from backend.core.pipeline.engine import fingerprints, lineage_status
from backend.core.pipeline.engine.builder import PipelineBuilder
from backend.core.pipeline.engine.code_generator import PipelineCodeGenerator
from backend.core.pipeline.engine.compare_metrics import primary_kind
from backend.core.pipeline.engine.connections import manager
from backend.core.pipeline.engine.control import (
    controls,
    execution_key,
    node_key,
    scraper_key,
    step_scope,
)
from backend.core.pipeline.engine.crash_resume import CRASH_RESUMES_KEY
from backend.core.pipeline.engine.dag_validator import DAGValidator
from backend.core.pipeline.engine.executor import PipelineExecutor
from backend.core.pipeline.engine.job_view import job_summary
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY, headline_metric
from backend.core.pipeline.engine.optimizer import PipelineOptimizer
from backend.core.pipeline.engine.plugins import NodeDispatcher, load_named
from backend.core.pipeline.engine.quotas import get_quota_gate
from backend.core.pipeline.engine.repeat import REPEAT_KEY
from backend.core.pipeline.engine.retry_handler import RetryHandler
from backend.core.pipeline.engine.run_store import STEP_KINDS, RunStore, pipeline_kind, run_kinds
from backend.core.pipeline.engine.scheduler import PipelineScheduler, PriorityScheduler, node_requirements
from backend.core.pipeline.engine.state_manager import PipelineStateManager, RedisStateStorage
from backend.core.pipeline.execution.async_executor import AsyncExecutor
from backend.core.pipeline.execution.resource_manager import ResourceManager
from backend.core.platform.config import settings
from backend.core.platform.database.base import default_url as run_store_url
from backend.core.platform.environment import capture_environment
from backend.core.platform.logging_config import mask_url_credentials
from backend.core.platform.storage.step_artifacts import PRODUCED_KEY
from backend.core.platform.trackers import TRACKERS, masked
from backend.core.tenancy.projects import DEFAULT_PROJECT, request_project
from backend.core.tenancy.secrets.redaction import Redactor, redactor_for

# The Redis-backed node dispatcher, loaded by name so the engine does not import its backend (plugins.py).
SHARED_MEMORY_DISPATCHER = "backend.core.pipeline.engine.orchestration.pipeline_bridge:SharedMemoryNodeDispatcher"

# Step types that pause/stop themselves and keep partial results.
GRACEFUL_NODE_TYPES = {"data_ingestion"}

logger = logging.getLogger(__name__)


def _to_uuid(value: Any) -> UUID:
    """Normalize a UUID or str into a UUID instance."""
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


ACTIVE_STATUSES = ("running", "paused", "created", "pending")


MODEL_CONSUMERS = ("evaluation", "batch_inference", "deployment")
# Result keys a step reports about how it ended, kept on the run record for gates and automations (D22 §4.6).
SIGNAL_KEYS = ("target_met", "stop_reason")


class InvalidInputError(ValueError):
    """A step would use a model that no longer matches the data or tokenizer it was built on."""


class RunNotActiveError(ValueError):
    """A pause, resume or stop was asked of a run that has ended."""


class RunStillActiveError(ValueError):
    """A run that is still running cannot be deleted."""


RUN_SAVE_INTERVAL = 2.0  # seconds between run-store saves of a running execution


def _definition_of(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """The submitted pipeline document as a re-run needs it: steps (id, name, type, settings) and edges, no job ids."""
    if not document:
        return None
    nodes = [
        {"id": n["id"], "name": n.get("name"), "type": n.get("type"), "config": n.get("config") or {},
         **({"run_if": n["run_if"]} if n.get("run_if") else {})}
        for n in document.get("nodes") or []
        if isinstance(n, dict) and n.get("id")
    ]
    repeats = document.get("repeats")
    return {"nodes": nodes, "edges": document.get("edges") or [], **({"repeats": repeats} if repeats else {})}


async def _run_environment() -> dict[str, Any] | None:
    """The environment a new run records; None (logged) if it cannot be read, as a run must still start."""
    try:
        environment = await asyncio.to_thread(capture_environment)
    except Exception:  # boundary: the record is informational and must never stop a run
        logger.exception("Could not capture the run environment")
        return None
    return environment.model_dump(mode="json")


class ExecutionContext:
    """Tracks state of a single pipeline execution."""

    def __init__(
        self,
        execution_id: UUID,
        pipeline: Pipeline,
        user_id: str | None,
        priority: JobPriority,
        start_time: datetime,
    ) -> None:
        self.execution_id = execution_id
        self.pipeline = pipeline
        self.user_id = user_id
        self.priority = priority
        self.start_time = start_time
        self.end_time: datetime | None = None
        self.status: str = "created"
        self.error: str | None = None
        self.optimization_summary: dict[str, Any] = {}
        self.execution_plan: list[list[str]] = []
        self.generated_code_path: str | None = None
        self.completed_nodes: list[str] = []
        self.failed_nodes: list[str] = []
        self.node_results: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.pipeline_id: str | None = None  # the saved pipeline (/pipelines/definitions) the run was started from
        self.retry_counts: dict[str, int] = {}
        self.result: dict[str, Any] | None = None
        self.project_id: str = DEFAULT_PROJECT  # the project the run belongs to (ISS-0045)
        self.run_number: int | None = None  # per-project run number ("Run #12"), set when the run starts
        self.environment: dict[str, Any] | None = None  # RunEnvironment of the process that started the run (ISS-0093)
        self.definition: dict[str, Any] | None = None  # the pipeline document the run was started with (ISS-0256)
        self.rerun_of: str | None = None  # the run this one repeats (ISS-0256)
        self.deterministic: bool = False  # a re-run with the recorded seeds pinned
        # What configured the run (D22 §5): {pipeline_revision, recipe: {id, revision, requested}, sweep: {id, trial}}.
        self.origin: dict[str, Any] = {}
        # Hides the project's secrets in messages and errors (ISS-0604); read with each update of the run.
        self.redact: Redactor = mask_url_credentials


class PipelineOrchestrator:
    """
    Main orchestrator that connects all components.
    Single source of truth for pipeline execution.
    """

    def __init__(self, num_workers: int = 4) -> None:
        self.redis = RedisStateStorage(url=settings.REDIS_URL)
        self.state_manager = PipelineStateManager(self.redis)
        self.scheduler = PipelineScheduler(PriorityScheduler())
        self.resource_manager = ResourceManager()
        self.retry_handler = RetryHandler()
        self.pipeline_optimizer = PipelineOptimizer()
        self.code_generator = PipelineCodeGenerator()

        self.pipeline_builder = PipelineBuilder(
            name="Global Pipeline",
            description="Pipeline builder for user-defined pipelines",
        )

        self.pipeline_executor = PipelineExecutor(
            state_manager=self.state_manager,
            scheduler=self.scheduler,
            retry_handler=self.retry_handler,
            resource_provider=self.resource_manager.get_available_resources,
        )

        self.async_executor = AsyncExecutor(
            self.pipeline_executor, self.resource_manager, num_workers
        )

        self.active_executions: dict[UUID, ExecutionContext] = {}
        # Strong references to the running executions' tasks: the event loop only keeps weak ones.
        self._execution_tasks: set[asyncio.Task[None]] = set()
        self._jobs: dict[UUID, BaseJob] = {}
        self._job_metadata: dict[UUID, dict[str, Any]] = {}
        self.active_jobs: dict[UUID, BaseJob] = {}
        self.node_dispatcher: NodeDispatcher | None = None
        # Durable run history (ISS-0004); opened in start(). Saves are throttled per run while it runs.
        self.run_store: RunStore | None = None
        self._run_saved_at: dict[str, float] = {}

        self._register_all_handlers()
        self._setup_event_handlers()

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get_active_jobs(self) -> list[dict[str, Any]]:
        return [job.model_dump() for job in self.active_jobs.values()]

    async def queued_job_count(self) -> int:
        """Jobs waiting in the in-process executor's queue."""
        return await self.async_executor.job_queue.get_queue_size()

    async def resize_worker_pool(self, num_workers: int) -> None:
        """Apply a new PIPELINE_WORKERS to the running in-process worker pool."""
        await self.async_executor.resize(num_workers)

    # ------------------------------------------------------------------
    # Handler registration
    # ------------------------------------------------------------------

    def _register_all_handlers(self) -> None:
        from backend.core.pipeline.engine.handlers.registry import (
            JOB_TYPE_TO_NODE_TYPE,
            build_node_handlers,
        )

        self.handlers = build_node_handlers()
        worker_handler_aliases = {
            job_type: self.handlers[node_type]
            for job_type, node_type in JOB_TYPE_TO_NODE_TYPE.items()
        }

        from backend.core.pipeline.compute.metering import with_metering
        from backend.core.pipeline.engine.hub_models import with_hub_models
        from backend.core.platform.storage.step_artifacts import with_artifacts
        from backend.core.tenancy.secrets.runtime import with_secrets

        for node_type, handler in self.handlers.items():
            self.pipeline_executor.register_node_handler(
                node_type, self._refusing_invalid(with_metering(with_artifacts(with_secrets(with_hub_models(handler.execute)))))
            )
        for job_type, handler in worker_handler_aliases.items():
            self.async_executor.register_handler(
                job_type, self._refusing_invalid(with_metering(with_artifacts(with_secrets(with_hub_models(handler.execute)))))
            )

        logger.info("Registered %d job handlers", len(self.handlers))

    def _refusing_invalid(self, execute: Callable[[Any], Awaitable[Any]]) -> Callable[[Any], Awaitable[Any]]:
        """``execute`` that first refuses a model whose training inputs changed in a breaking way (D22 §6.4)."""

        async def run(job: Any) -> Any:
            await self._check_model_input(job)
            return await execute(job)

        return run

    async def _check_model_input(self, job: Any) -> None:
        job_type = getattr(getattr(job, "job_type", None), "value", getattr(job, "job_type", None))
        if job_type not in MODEL_CONSUMERS:
            return
        meta = getattr(job, "metadata", None) or {}
        model = getattr(getattr(job, "config", None), "model_path", None)
        if not model or not isinstance(meta, dict) or meta.get("allow_invalid_inputs"):
            return
        reasons = await self.invalid_reasons(str(model), meta.get("project_id"))
        if reasons:
            raise InvalidInputError(
                f"Model '{model}' was trained on an input that has since changed in a breaking way: "
                + "; ".join(reasons)
                + ". Retrain it, or set allow_invalid_inputs to run anyway."
            )

    async def artifact_status(self, uri: str, project_id: str | None = None) -> dict[str, Any]:
        """Whether an artifact still matches the inputs it was made from (D22 §6.5): its ``status`` (``current``,
        ``stale``, ``invalid`` or ``unknown``), and the ``changes`` under it: each input that changed, with the
        contract comparison's reasons when it was read. Only paths a run of the project recorded are hashed."""
        graph = await self.lineage(uri, project_id, "up", 20)
        if not graph["edges"]:
            return {"uri": uri, "status": lineage_status.CURRENT, "changes": []}
        now = await asyncio.to_thread(lineage_status.current_hashes, {e["src"] for e in graph["edges"]})
        graded = await asyncio.to_thread(lineage_status.with_status, graph, now, lineage_status.contract_now)
        status = next((n["status"] for n in graded["nodes"] if n["uri"] == uri), lineage_status.CURRENT)
        changes = [
            {"input": e["src"], "status": e["status"], "result": (e.get("change") or {}).get("result"),
             "reasons": (e.get("change") or {}).get("reasons", [])}
            for e in graded["edges"] if e["status"] in (lineage_status.STALE, lineage_status.INVALID)
        ]
        return {"uri": uri, "status": status, "changes": changes}

    async def invalid_reasons(self, model: str, project_id: str | None = None) -> list[str]:
        """Why a stored model is ``invalid`` (what changed under it), or an empty list when it is fine or unknown."""
        found = await self.artifact_status(model, project_id)
        if found["status"] != lineage_status.INVALID:
            return []
        return [r for c in found["changes"] if c["status"] == lineage_status.INVALID for r in c["reasons"]]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    async def validate_pipeline(self, pipeline_json: dict[str, Any]) -> bool:
        validator = await DAGValidator.from_dict(pipeline_json)
        is_valid, errors = validator.validate()
        if not is_valid:
            raise ValueError(f"Invalid pipeline definition: {errors}")
        return is_valid

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _setup_event_handlers(self) -> None:
        # Long-running handlers stream progress through this hook.
        from backend.core.pipeline.engine.handlers import base_handler as _base_handler

        async def stage_report(execution_id: str, node_id: str | None, job_id: str, data: dict[str, Any]) -> None:
            await self._emit_execution_update(
                {"execution_id": execution_id, "node_id": node_id, **data}, job_id=job_id)

        _base_handler.stage_reporter = stage_report

        @self.pipeline_executor.on(ExecutionEvent.NODE_STARTED)
        async def on_node_started(data: dict[str, Any]) -> None:
            execution_id = data.get("execution_id")
            node_id = data.get("node_id")
            job_id = data.get("job_id")
            node_name = data.get("node_name")
            node_type = data.get("node_type")

            if execution_id is None or node_id is None:
                logger.error("Invalid NODE_STARTED event: missing execution_id or node_id")
                return

            execution_id = _to_uuid(execution_id)
            node_id_str = str(node_id)

            logger.info(
                "Node %s (%s) started for execution %s",
                node_name, node_type, execution_id,
            )

            await self._emit_execution_update(
                {
                    "execution_id": str(execution_id),
                    "node_id": node_id_str,
                    "node_status": "running",
                    "progress": 0,
                    "message": f"Node {node_name or node_id_str} started",
                    "level": "info",
                },
                job_id=job_id,
            )

        @self.pipeline_executor.on(ExecutionEvent.NODE_COMPLETED)
        async def on_node_completed(data: dict[str, Any]) -> None:
            execution_id = data.get("execution_id")
            node_id = data.get("node_id")
            job_id = data.get("job_id")
            result = data.get("result")

            if execution_id is None or node_id is None:
                logger.error("Invalid NODE_COMPLETED event: missing execution_id or node_id")
                return

            execution_id = _to_uuid(execution_id)
            node_id_str = str(node_id)

            logger.info("Node %s completed for execution %s", node_id_str, execution_id)

            if execution_id in self.active_executions:
                ctx = self.active_executions[execution_id]
                if node_id_str not in ctx.completed_nodes:
                    ctx.completed_nodes.append(node_id_str)
                ctx.node_results[node_id_str] = result

                if len(ctx.completed_nodes) == len(ctx.pipeline.nodes):
                    ctx.status = "completed"
                    ctx.end_time = datetime.now(UTC)
                    await self._notify_execution_complete(execution_id, ctx)
            else:
                logger.warning("Execution %s not found in active executions", execution_id)

            await self._emit_execution_update(
                {
                    "execution_id": str(execution_id),
                    "node_id": node_id_str,
                    "node_status": "completed",
                    "progress": 100,
                    "result": result,
                    "message": f"Node {node_id_str} completed",
                    "level": "success",
                },
                job_id=job_id,
            )

        @self.pipeline_executor.on(ExecutionEvent.NODE_SKIPPED)
        async def on_node_skipped(data: dict[str, Any]) -> None:
            """A step a ``run_if`` gate (or a skipped step it needs) kept from running: recorded as skipped, and it
            counts towards the run being complete."""
            execution_id, node_id = data.get("execution_id"), data.get("node_id")
            if execution_id is None or node_id is None:
                return
            execution_id, node_id_str, reason = _to_uuid(execution_id), str(node_id), str(data.get("reason") or "")
            ctx = self.active_executions.get(execution_id)
            if ctx is not None:
                if node_id_str not in ctx.completed_nodes:
                    ctx.completed_nodes.append(node_id_str)
                ctx.node_results[node_id_str] = {"skipped": True, "reason": reason}
                if len(ctx.completed_nodes) == len(ctx.pipeline.nodes) and not ctx.failed_nodes:
                    ctx.status = "completed"
                    ctx.end_time = datetime.now(UTC)
                    await self._notify_execution_complete(execution_id, ctx)
            await self._emit_execution_update(
                {
                    "execution_id": str(execution_id),
                    "node_id": node_id_str,
                    "node_status": "skipped",
                    "message": f"Step {node_id_str} skipped: {reason}",
                    "level": "info",
                },
                job_id=data.get("job_id"),
            )

        @self.pipeline_executor.on(ExecutionEvent.NODE_FAILED)
        async def on_node_failed(data: dict[str, Any]) -> None:
            execution_id = data.get("execution_id")
            node_id = data.get("node_id")
            job_id = data.get("job_id")
            error = data.get("error")

            if execution_id is None or node_id is None:
                logger.error("Invalid NODE_FAILED event: missing execution_id or node_id")
                return

            execution_id = _to_uuid(execution_id)
            node_id_str = str(node_id)

            logger.error(
                "Node %s failed for execution %s: %s",
                node_id_str, execution_id, error,
            )

            if data.get("stopped"):
                ctx = self.active_executions.get(execution_id)
                if ctx is not None:
                    if node_id_str not in ctx.failed_nodes:
                        ctx.failed_nodes.append(node_id_str)
                    ctx.errors[node_id_str] = str(error)
                await self._emit_execution_update(
                    {
                        "execution_id": str(execution_id),
                        "node_id": node_id_str,
                        "node_status": "cancelled",
                        "error": str(error),
                        "message": str(error),
                        "level": "warning",
                    },
                    job_id=job_id,
                )
                return

            ctx = self.active_executions.get(execution_id)
            if ctx is not None:
                if node_id_str not in ctx.failed_nodes:
                    ctx.failed_nodes.append(node_id_str)
                ctx.errors[node_id_str] = str(error)
                ctx.status = "failed"
                ctx.end_time = datetime.now(UTC)
                await self._notify_execution_failed(execution_id, ctx)

            await self._emit_execution_update(
                {
                    "execution_id": str(execution_id),
                    "node_id": node_id_str,
                    "node_status": "failed",
                    "progress": 0,
                    "error": str(error),
                    "message": f"Node {node_id_str} failed: {error}",
                    "level": "error",
                },
                job_id=job_id,
            )

        @self.pipeline_executor.on(ExecutionEvent.PIPELINE_STARTED)
        async def on_pipeline_started(data: dict[str, Any]) -> None:
            execution_id = data.get("execution_id")
            pipeline_name = data.get("pipeline_name")

            if execution_id is None:
                logger.error("Invalid PIPELINE_STARTED event: missing execution_id")
                return

            execution_id = _to_uuid(execution_id)
            logger.info("Pipeline %s started (execution: %s)", pipeline_name, execution_id)

            if execution_id in self.active_executions:
                self.active_executions[execution_id].status = "running"
                self.active_executions[execution_id].start_time = datetime.now(UTC)

            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "pipeline_status": "running",
                "pipeline_name": pipeline_name,
                "message": f"Pipeline {pipeline_name} started",
                "level": "info",
            })

        @self.pipeline_executor.on(ExecutionEvent.PIPELINE_PAUSED)
        async def on_pipeline_paused(data: dict[str, Any]) -> None:
            execution_id = _to_uuid(data["execution_id"])
            if execution_id in self.active_executions:
                self.active_executions[execution_id].status = "paused"
            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "pipeline_status": "paused",
                "message": "Pipeline paused: no new step will start until it is resumed",
                "level": "warning",
            })

        @self.pipeline_executor.on(ExecutionEvent.PIPELINE_RESUMED)
        async def on_pipeline_resumed(data: dict[str, Any]) -> None:
            execution_id = _to_uuid(data["execution_id"])
            if execution_id in self.active_executions:
                self.active_executions[execution_id].status = "running"
            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "pipeline_status": "running",
                "message": "Pipeline resumed",
                "level": "info",
            })

        @self.pipeline_executor.on(ExecutionEvent.PIPELINE_COMPLETED)
        async def on_pipeline_completed(data: dict[str, Any]) -> None:
            execution_id = data.get("execution_id")
            status = data.get("status", "completed")

            if execution_id is None:
                logger.error("Invalid PIPELINE_COMPLETED event: missing execution_id")
                return

            execution_id_str = _to_uuid(execution_id)
            logger.info("Pipeline %s completed with status: %s", execution_id_str, status)

            if execution_id_str in self.active_executions:
                self.active_executions[execution_id_str].status = status
                self.active_executions[execution_id_str].end_time = datetime.now(UTC)

            await self._emit_execution_update({
                "execution_id": str(execution_id_str),
                "pipeline_status": status,
                "message": f"Pipeline completed with status: {status}",
                "level": "success" if status == "completed" else "error",
            })

        @self.pipeline_executor.on(ExecutionEvent.PIPELINE_FAILED)
        async def on_pipeline_failed(data: dict[str, Any]) -> None:
            execution_id = data.get("execution_id")
            error = data.get("error")

            if execution_id is None:
                logger.error("Invalid PIPELINE_FAILED event: missing execution_id")
                return

            execution_id_str = _to_uuid(execution_id)
            logger.error("Pipeline %s failed: %s", execution_id_str, error)

            cancelled = bool(data.get("cancelled"))
            if execution_id_str in self.active_executions:
                self.active_executions[execution_id_str].status = "cancelled" if cancelled else "failed"
                self.active_executions[execution_id_str].end_time = datetime.now(UTC)
                self.active_executions[execution_id_str].error = str(error)

            await self._emit_execution_update({
                "execution_id": str(execution_id_str),
                "pipeline_status": "cancelled" if cancelled else "failed",
                "error": str(error),
                "message": str(error) if cancelled else f"Pipeline failed: {error}",
                "level": "warning" if cancelled else "error",
            })

    # ==================== Job Management ====================

    async def execute_job(
        self, job_id: UUID, project_id: str | None = None, pipeline_id: str | None = None
    ) -> dict[str, Any]:
        """Execute a single registered job; ``project_id`` and ``pipeline_id`` are recorded on its run when given."""
        job = self._jobs.get(job_id)
        if not job:
            logger.error("Job %s not found for execution", job_id)
            return {
                "job_id": str(job_id),
                "execution_id": None,
                "status": "error",
                "error": f"Job {job_id} not found",
            }

        try:
            pipeline = self._build_single_job_pipeline(job)

            result = await self._execute_pipeline(
                pipeline,
                user_id=job.user_id,
                priority=job.priority,
                # Without one given, the run belongs to the job's project (set when it was registered, ISS-0219).
                project_id=project_id or str((job.metadata or {}).get("project_id") or DEFAULT_PROJECT),
                pipeline_id=pipeline_id,
            )

            execution_id = result.get("execution_id")

            try:
                job.execution_id = UUID(str(execution_id)) if execution_id else None
            except (ValueError, TypeError, AttributeError):
                logger.warning("Could not store execution_id on job %s", job_id)

            return {
                "job_id": str(job_id),
                "execution_id": str(execution_id) if execution_id else None,
                "status": result.get("status", "started"),
                "message": "Job execution started successfully",
            }

        except Exception as e:
            logger.exception("Failed to execute job %s", job_id)
            return {
                "job_id": str(job_id),
                "execution_id": None,
                "status": "error",
                "error": str(e),
            }

    def _build_single_job_pipeline(self, job: BaseJob) -> Pipeline:
        metadata = self._job_metadata.get(job.job_id)
        if not metadata:
            raise ValueError(
                f"No registered metadata for job {job.job_id}; "
                "was register_job called for this job?"
            )

        builder = PipelineBuilder(
            name=f"{job.job_type.value}-{job.job_id}",
            description=f"Single-job pipeline for {job.job_id}",
        )
        builder.add_node(
            name=metadata["name"],
            node_type=metadata["node_type"],
            resources=metadata["resources"],
            retry_policy=metadata["retry_policy"],
            metadata=metadata["metadata"],
            position=(0, 0),
            job=job,
        )
        return builder.build()

    def register_job(self, job: BaseJob, metadata: dict[str, Any]) -> UUID:
        """Register a job in the orchestrator."""
        # Ensure the job_id is available to event handlers.
        metadata.setdefault("metadata", {})
        metadata["metadata"]["job_id"] = str(job.job_id)

        self.add_node_to_pipeline(
            name=metadata["name"],
            node_type=metadata["node_type"],
            resources=metadata["resources"],
            metadata=metadata["metadata"],
            retry_policy=metadata["retry_policy"],
            position=metadata["position"],
            job=job,
        )
        # Jobs made through the per-stage routes belong to the request's project (ISS-0046).
        job.metadata.setdefault("project_id", request_project.get() or DEFAULT_PROJECT)
        self._jobs[job.job_id] = job
        self._job_metadata[job.job_id] = metadata
        logger.info("Job %s registered with type %s", job.job_id, job.job_type.value)
        return job.job_id

    async def remove_job(self, job_id: UUID) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            logger.error("Job %s not found for removal", job_id)
            return False
        if job.execution_id:
            await self.cancel_execution(job.execution_id)
        job.mark_removed()
        await self._persist_jobs([job])
        await manager.notify_job_update(str(job_id), {
            "status": "removed",
            "message": "Job removed by user",
        })
        return True

    def get_job(self, job_id: UUID) -> BaseJob | None:
        return self._jobs.get(job_id)

    def job_project(self, job_id: Any) -> str | None:
        """The project a job belongs to; None for an unknown job."""
        try:
            job = self._jobs.get(_to_uuid(job_id))
        except ValueError:
            return None
        if job is None:
            return None
        return str((job.metadata or {}).get("project_id") or DEFAULT_PROJECT)

    def message_project(self, data: dict[str, Any]) -> str | None:
        """The project a live update belongs to, from the execution or job it names; None if it names neither."""
        inner = data.get("data")
        sources: list[dict[str, Any]] = [data, inner] if isinstance(inner, dict) else [data]
        for source in sources:
            execution_id = source.get("execution_id")
            if execution_id:
                try:
                    ctx = self.active_executions.get(_to_uuid(execution_id))
                except ValueError:
                    ctx = None
                if ctx is not None:
                    return ctx.project_id
            job_id = source.get("job_id")
            if job_id:
                project = self.job_project(job_id)
                if project is not None:
                    return project
        return None

    def update_job(self, job_id: UUID, **kwargs: Any) -> bool:
        job = self._jobs.get(job_id)
        if job:
            for key, value in kwargs.items():
                if hasattr(job, key):
                    setattr(job, key, value)
            job.updated_at = datetime.now(UTC)
            return True
        return False

    def list_executions(self, limit: int = 20, project_id: str | None = None) -> list[dict[str, Any]]:
        """Most recent pipeline executions of this process, newest first; ``project_id`` keeps one project's."""
        contexts = sorted(
            (c for c in self.active_executions.values() if project_id is None or c.project_id == project_id),
            key=lambda c: c.start_time,
            reverse=True,
        )
        return [self._execution_entry(ctx) for ctx in contexts[:limit]]

    async def list_executions_with_history(
        self, limit: int = 20, project_id: str | None = None, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Runs in memory plus earlier ones from the run store, newest first: ``limit`` of them after the first
        ``offset`` (a page of the list)."""
        wanted = limit + offset  # both sources are asked for the newest ``wanted`` runs, then merged and cut to the page
        current = self.list_executions(wanted, project_id)
        stored = (
            await self.run_store.list(wanted, exclude={r["execution_id"] for r in current}, project_id=project_id)
            if self.run_store is not None
            else []
        )
        merged = current + stored
        merged.sort(key=lambda r: r.get("started_at") or "", reverse=True)
        page = merged[offset : offset + limit]
        for run in page:  # entries are fresh dicts (snapshots), so they are annotated in place
            run["headline_metric"] = headline_metric(run.get("steps") or [])
            run["pipeline_kind"] = pipeline_kind(run.get("steps") or [])
            run["run_kinds"] = run_kinds(run.get("steps") or [])
            run["compare_kind"] = primary_kind(run["run_kinds"])
            # Beside the steps, not in them: a step is part of the run record that bundles and comparisons read.
            run["step_kinds"] = {
                str(step.get("node_id")): STEP_KINDS.get(str(step.get("type") or ""), "other")
                for step in run.get("steps") or []
            }
        return page

    async def record_refused_run(
        self,
        pipeline_json: dict[str, Any],
        reason: str,
        project_id: str,
        pipeline_id: str | None = None,
        origin: dict[str, Any] | None = None,
    ) -> str | None:
        """Keep a run the server refused to start (a check or validation failed before any step ran) in the run
        history as a failed run, so Runs lists it and its failure page and log say why. The step the reason names
        (by id or name), else the first, is the failed one; the others are recorded as not run. Returns the run id,
        or None without a run store."""
        if self.run_store is None:
            return None
        nodes = [n for n in pipeline_json.get("nodes") or [] if isinstance(n, dict) and n.get("id")]
        named = next(
            (n for n in nodes if str(n["id"]) in reason or (n.get("name") and str(n["name"]) in reason)),
            nodes[0] if nodes else None,
        )
        reason = (await redactor_for(project_id))(reason)  # it may quote a setting (ISS-0604)
        message = f"The run was refused before it started: {reason}"
        now = datetime.now(UTC).isoformat()
        execution_id = str(uuid4())
        origin = origin or {}
        snapshot = {
            "execution_id": execution_id,
            "pipeline_name": str(pipeline_json.get("name") or "Pipeline"),
            "pipeline_id": pipeline_id,
            "project_id": project_id,
            "run_number": await self._next_run_number(project_id),
            "status": "failed",
            "started_at": now,
            "ended_at": now,
            "nodes": len(nodes),
            "completed_nodes": [],
            "failed_nodes": [str(named["id"])] if named else [],
            "error": message,
            "refused": True,
            "pipeline_revision": origin.get("pipeline_revision"),
            "steps": [
                {
                    "node_id": str(n["id"]),
                    "name": n.get("name") or n["id"],
                    "type": n.get("type"),
                    "status": "failed" if n is named else "pending",
                    "error": message if n is named else None,
                }
                for n in nodes
            ],
        }
        try:
            await self.run_store.save(snapshot)
            await self.run_store.append_log(execution_id, message, "error", str(named["id"]) if named else None)
        except Exception:  # history must never hide the refusal itself
            logger.exception("Could not record the refused run of %s", snapshot["pipeline_name"])
            return None
        logger.warning("Run of %s refused: %s (recorded as %s)", snapshot["pipeline_name"], reason, execution_id)
        return execution_id

    async def _next_run_number(self, project_id: str) -> int:
        """The next per-project run number: one more than the highest number among stored and live runs."""
        live = [c.run_number or 0 for c in self.active_executions.values() if c.project_id == project_id]
        stored = await self.run_store.max_run_number(project_id) if self.run_store is not None else 0
        return max([stored, *live]) + 1

    async def _persist_run(self, execution_id: Any, force: bool = False) -> None:
        """Save the run's snapshot; at most every RUN_SAVE_INTERVAL seconds unless forced (start and end)."""
        if self.run_store is None:
            return
        key = _to_uuid(execution_id)
        ctx = self.active_executions.get(key)
        if ctx is None:
            return
        now = asyncio.get_running_loop().time()
        if not force and now - self._run_saved_at.get(str(key), 0.0) < RUN_SAVE_INTERVAL:
            return
        self._run_saved_at[str(key)] = now
        try:
            await self.run_store.save(self._execution_entry(ctx))
        except Exception:  # history must never break a run
            logger.exception("Could not persist run %s", key)
        await self._persist_jobs([j for j in self._jobs.values() if j.execution_id == key])

    async def _persist_jobs(self, jobs: list[BaseJob]) -> None:
        """Save the jobs' list view to the run store (ISS-0004); configs are not stored."""
        if self.run_store is None or not jobs:
            return
        try:
            await self.run_store.save_jobs([self._job_view(job) for job in jobs])
        except Exception:  # history must never break a run
            logger.exception("Could not persist %d job(s)", len(jobs))

    def redact_job(self, execution_id: UUID | None, data: dict[str, Any]) -> dict[str, Any]:
        """``data`` of a job with the secrets of its run's project hidden in its message and error (ISS-0604)."""
        ctx = self.active_executions.get(execution_id) if execution_id else None
        redact = ctx.redact if ctx is not None else mask_url_credentials
        return {k: redact(v) if k in ("error", "message") and isinstance(v, str) else v for k, v in data.items()}

    def _job_view(self, job: BaseJob) -> dict[str, Any]:
        return self.redact_job(job.execution_id, job_summary(job))

    def _execution_entry(self, ctx: "ExecutionContext") -> dict[str, Any]:
        return {
            "execution_id": str(ctx.execution_id),
            "pipeline_name": ctx.pipeline.name,
            "pipeline_id": ctx.pipeline_id,
            "project_id": ctx.project_id,
            "run_number": ctx.run_number,
            "status": ctx.status,
            "started_at": ctx.start_time.isoformat() if ctx.start_time else None,
            "ended_at": ctx.end_time.isoformat() if ctx.end_time else None,
            "nodes": len(ctx.pipeline.nodes),
            "completed_nodes": list(ctx.completed_nodes),
            "failed_nodes": list(ctx.failed_nodes),
            "error": ctx.redact(ctx.error) if ctx.error else ctx.error,
            "control": controls.get(execution_key(ctx.execution_id)),
            "environment": ctx.environment,
            "definition": ctx.definition,
            "rerun_of": ctx.rerun_of,
            "deterministic": ctx.deterministic,
            "pipeline_revision": ctx.origin.get("pipeline_revision"),
            "recipe_binding": ctx.origin.get("recipe"),
            "sweep_trial": ctx.origin.get("sweep"),
            "definition_hash": fingerprints.definition_hash(ctx.definition),
            "steps": [self._node_summary(ctx, node) for node in ctx.pipeline.nodes.values()],
        }

    def _node_summary(self, ctx: ExecutionContext, node: PipelineNode) -> dict[str, Any]:
        job = node.job
        status = node.status.value if hasattr(node.status, "value") else str(node.status)
        config = getattr(job, "config", None)
        if config is not None and hasattr(config, "model_dump"):
            settings_view = config.model_dump(mode="json")
        else:
            settings_view = dict(node.config.parameters or {})
        progress = getattr(job, "progress", None) if job is not None else None
        meta = getattr(job, "metadata", None) or {}
        live = meta.get("stage_status") or {}
        output = (node.metadata or {}).get("output") or getattr(job, "result", None) or {}
        if not isinstance(output, dict):
            output = {}
        settings_hash = fingerprints.config_hash(settings_view)
        input_hashes = output.get("input_hashes") or meta.get("input_hashes")
        code_version = (getattr(ctx, "environment", None) or {}).get("code_version")
        return {
            **({"repeat": node.metadata[REPEAT_KEY]} if node.metadata.get(REPEAT_KEY) else {}),
            "config_hash": settings_hash,
            "fingerprint": fingerprints.step_fingerprint(
                node.type.value, settings_hash, input_hashes,
                bool(ctx.pipeline.get_dependencies(node.id)) or bool(meta.get("hash_inputs")), code_version,
            ),
            "message": ctx.redact(str(live["message"])) if live.get("message") else None,
            "summary": output.get("summary"),
            "outputs": {k: output[k] for k in ("output_path", "model_path", "endpoint", "routes", "report_path",
                                                    "checkpoint", "model_graph",
                                                    # a plugin stage's outputs, by kind (D27 §5): kept for a re-run
                                                    *(output.get(PRODUCED_KEY) or ()))
                        if isinstance(output.get(k), str)},
            "artifacts": output["artifacts"] if isinstance(output.get("artifacts"), dict) else {},
            # A plugin stage's views (D27 §6) and the folder their files are in.
            **({"views": output["views"], "views_dir": output.get("output_dir")} if isinstance(output.get("views"), list)
               else {}),
            "resolved_inputs": meta.get("resolved_inputs"),
            "input_hashes": output.get("input_hashes") or meta.get("input_hashes"),
            "metric_series": meta.get(METRIC_SERIES_KEY) or [],
            # What a training step ended with (the best epoch's model, not the series' last point) and its time.
            "metrics": output["metrics"] if isinstance(output.get("metrics"), dict) else None,
            "train_seconds": output.get("seconds"),
            "stats": output["stats"] if isinstance(output.get("stats"), dict) else None,
            "signals": {k: output[k] for k in SIGNAL_KEYS if k in output} or None,
            "node_id": node.id,
            "name": node.name,
            "type": node.type.value,
            "status": status,
            "started_at": node.start_time.isoformat() if node.start_time else None,
            "ended_at": node.end_time.isoformat() if node.end_time else None,
            "job_id": str(job.job_id) if job is not None else None,
            "progress": progress,
            "error": ctx.redact(str(node.error)) if node.error else node.error,
            "control": controls.node_state(ctx.execution_id, node.id),
            "depends_on": ctx.pipeline.get_dependencies(node.id),
            "settings": settings_view,
            "editable": status == "pending",
            "graceful": self._graceful(node),
            # Where the step ran and its measured peaks (ISS-0185, ISS-0091); a running local step has them on its job.
            "placement": (node.metadata or {}).get(PLACEMENT_KEY) or meta.get(PLACEMENT_KEY),
            "resource_peak": (node.metadata or {}).get(PEAK_KEY) or meta.get(PEAK_KEY),
            # Why a ready step waits (quota), worker crashes it resumed from and times it was preempted.
            "queue_reason": (node.metadata or {}).get("queue_reason"),
            "crash_resumes": (node.metadata or {}).get(CRASH_RESUMES_KEY) or meta.get(CRASH_RESUMES_KEY) or [],
            "preemptions": (node.metadata or {}).get("preemptions") or [],
            # The scheduler's reservation (cached on the node at admission), once the step was admitted.
            "memory_reserved_gb": node_requirements(node, ctx.pipeline)[1] if node.start_time else None,
        }

    async def update_node_settings(self, execution_id: UUID, node_id: str,
                                   changes: dict[str, Any]) -> dict[str, Any]:
        """
        Change the settings of a step that has not started yet. A running or
        finished step can't change; re-run the pipeline for that.
        """
        ctx, node = self._find_node(execution_id, node_id)
        status = node.status.value if hasattr(node.status, "value") else str(node.status)
        if status != "pending":
            raise ValueError(f"Step '{node.name}' is {status}; only steps that haven't started can be edited")
        job = node.job
        config = getattr(job, "config", None)
        if job is not None and config is not None and hasattr(config, "model_dump"):
            merged = {**config.model_dump(), **changes}
            job.config = type(config)(**merged)  # validates
            node.config.parameters = {**(node.config.parameters or {}), **changes}
        else:
            node.config.parameters = {**(node.config.parameters or {}), **changes}
        await self._emit_execution_update({
            "execution_id": str(execution_id),
            "node_id": node_id,
            "message": f"{node.name}: settings changed ({', '.join(sorted(changes))})",
            "level": "info",
        }, job_id=str(job.job_id) if job is not None else None)
        return self._node_summary(ctx, node)

    def list_jobs(
        self,
        job_type: str | None = None,
        status: str | None = None,
        user_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Jobs, newest first. Inside an API request they are limited to the request's project (ISS-0046)."""
        jobs_list = list(self._jobs.values())
        jobs_list.sort(key=lambda x: x.created_at, reverse=True)
        project_id = project_id or request_project.get()
        if project_id:
            jobs_list = [
                j for j in jobs_list if str((j.metadata or {}).get("project_id") or DEFAULT_PROJECT) == project_id
            ]

        if job_type:
            jobs_list = [j for j in jobs_list if j.job_type.value == job_type]
        if status:
            jobs_list = [j for j in jobs_list if j.status.value == status]
        if user_id:
            jobs_list = [j for j in jobs_list if j.user_id == user_id]

        total = len(jobs_list)
        paginated_jobs = jobs_list[offset:offset + limit]

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "jobs": paginated_jobs,
        }

    async def list_jobs_with_history(
        self, status: str | None = None, limit: int = 100, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        """This process's jobs (list view), then stored ones from earlier processes, newest first."""
        project_id = project_id or request_project.get() or DEFAULT_PROJECT
        live = [self._job_view(j) for j in self.list_jobs(status=status, limit=limit, project_id=project_id)["jobs"]]
        if self.run_store is None or len(live) >= limit:
            return live
        stored = await self.run_store.list_jobs(
            project_id, status, limit - len(live), exclude={str(j) for j in self._jobs}
        )
        return [*live, *stored]

    async def job_record(self, job_id: str) -> dict[str, Any] | None:
        """A job's list view, from memory or, after a restart, from the run store."""
        try:
            job = self._jobs.get(_to_uuid(job_id))
        except ValueError:
            return None
        if job is not None:
            return self._job_view(job)
        if self.run_store is None:
            return None
        return await self.run_store.get_job(str(_to_uuid(job_id)))

    # ==================== Pipeline Builder ====================

    def add_node_to_pipeline(
        self,
        name: str,
        node_type: NodeType,
        resources: dict[str, Any],
        retry_policy: dict[str, Any],
        metadata: dict[str, Any],
        position: tuple[Any, ...],
        job: Any | None = None,
    ) -> "PipelineOrchestrator":
        self.pipeline_builder.add_node(
            name=name,
            node_type=node_type,
            resources=resources,
            retry_policy=retry_policy or {"max_retries": 3, "strategy": "exponential"},
            metadata=metadata,
            position=position,
            job=job,
        )
        return self

    def add_edge_to_pipeline(
        self, source: str, target: str, condition: str, label: str
    ) -> "PipelineOrchestrator":
        self.pipeline_builder.add_edge(source, target, condition, label)
        return self

    def clear_pipeline(self) -> "PipelineOrchestrator":
        return self

    def get_pipeline(self) -> Pipeline:
        return self.pipeline_builder.build()

    # ==================== Execution ====================

    async def execute_current_pipeline(
        self,
        user_id: str | None = None,
        priority: JobPriority = JobPriority.NORMAL,
    ) -> dict[str, Any]:
        pipeline = self.pipeline_builder.build()
        return await self._execute_pipeline(pipeline, user_id, priority)

    async def _execute_pipeline(
        self,
        pipeline: Pipeline,
        user_id: str | None = None,
        priority: JobPriority = JobPriority.NORMAL,
        project_id: str = DEFAULT_PROJECT,
        pipeline_id: str | None = None,
        definition: dict[str, Any] | None = None,
        rerun_of: str | None = None,
        deterministic: bool = False,
        origin: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        optimization_result = self.pipeline_optimizer.optimize(pipeline)
        pipeline = optimization_result.pipeline
        execution_id = uuid4()

        generated_code = self.code_generator.generate(
            pipeline=pipeline,
            execution_plan=optimization_result.execution_plan,
            optimization_summary=optimization_result.summary,
            execution_id=execution_id,
            user_id=user_id,
            priority=priority,
        )

        execution_context = ExecutionContext(
            execution_id=execution_id,
            pipeline=pipeline,
            user_id=user_id,
            priority=priority,
            start_time=datetime.now(UTC),
        )
        execution_context.optimization_summary = optimization_result.summary
        execution_context.execution_plan = optimization_result.execution_plan
        execution_context.generated_code_path = generated_code["path"]
        execution_context.project_id = project_id
        execution_context.pipeline_id = pipeline_id
        execution_context.definition = _definition_of(definition)
        execution_context.rerun_of = rerun_of
        execution_context.deterministic = deterministic
        execution_context.origin = {k: v for k, v in (origin or {}).items() if v is not None}
        execution_context.run_number = await self._next_run_number(project_id)
        execution_context.environment = await _run_environment()
        for node in pipeline.nodes.values():  # the run's jobs belong to its project (ISS-0046)
            job_metadata = getattr(node.job, "metadata", None)
            if isinstance(job_metadata, dict):
                job_metadata["project_id"] = project_id
                job_metadata["run_number"] = execution_context.run_number
        self.active_executions[execution_id] = execution_context
        get_quota_gate().register_execution(execution_id, project_id, priority.value)
        await self._persist_run(execution_id, force=True)

        logger.info(
            "Created optimized execution %s for pipeline %s: %s",
            execution_id,
            pipeline.name,
            optimization_result.summary,
        )

        await self.state_manager.save_state(execution_id, pipeline)

        task = asyncio.create_task(self._execute_pipeline_async(execution_id, pipeline, execution_context))
        self._execution_tasks.add(task)
        task.add_done_callback(self._execution_tasks.discard)

        return {
            "execution_id": execution_id,
            "pipeline_id": pipeline.id,
            "pipeline_name": pipeline.name,
            "status": "started",
            "optimization": optimization_result.summary,
            "execution_plan": optimization_result.execution_plan,
            "generated_code_path": generated_code["path"],
            "timestamp": datetime.now(UTC).isoformat(),
        }

    async def _execute_pipeline_async(
        self,
        execution_id: UUID,
        pipeline: Pipeline,
        context: ExecutionContext,
    ) -> None:
        try:
            context.status = "running"

            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "pipeline_status": "running",
                "pipeline_name": pipeline.name,
                "optimization": context.optimization_summary,
                "execution_plan": context.execution_plan,
                "generated_code_path": context.generated_code_path,
                "message": "Execution started",
                "level": "info",
            })

            result = await self.pipeline_executor.execute_pipeline(
                pipeline=pipeline,
                execution_id=execution_id,
                resource_availability=await self.resource_manager.get_available_resources(),
            )

            context.status = result["status"]
            context.end_time = datetime.now(UTC)
            context.result = result

            await self.state_manager.save_state(execution_id, pipeline)

            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "pipeline_status": result["status"],
                "optimization": context.optimization_summary,
                "execution_plan": context.execution_plan,
                "generated_code_path": context.generated_code_path,
                "duration": (context.end_time - context.start_time).total_seconds(),
                "message": f"Execution completed with status {result['status']}",
                "level": "success" if result["status"] == "completed" else "error",
            })

            logger.info(
                "Execution %s completed with status: %s",
                execution_id, result["status"],
            )

        except Exception as e:
            logger.exception("Execution %s failed: %s", execution_id, e)
            context.status = "failed"
            context.error = str(e)

            for job_id, job in self._jobs.items():
                if getattr(job, "execution_id", None) == execution_id:
                    job.mark_failed(str(e))
                    await manager.notify_job_update(str(job_id), {
                        "status": "failed",
                        "error": str(e),
                    })
                    break

            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "pipeline_status": "failed",
                "error": str(e),
                "message": f"Execution failed: {e}",
                "level": "error",
            })

        finally:
            get_quota_gate().unregister_execution(execution_id)
            await self.state_manager.cleanup_checkpoints(execution_id)
            if TRACKERS:  # on its own: a slow tracker must not hold up the run's end
                task = asyncio.create_task(self._track_run(context))
                self._execution_tasks.add(task)
                task.add_done_callback(self._execution_tasks.discard)

    async def _track_run(self, context: ExecutionContext) -> None:
        """Hand the finished run to the trackers of plugins (kind ``tracker``), its secrets masked."""
        run = masked(self._execution_entry(context), context.redact)
        for tracker in list(TRACKERS.values()):
            # A plugin's code: whatever it raises is only logged, tracking must never break a run.
            [failure] = await asyncio.gather(asyncio.to_thread(tracker.log_run, run), return_exceptions=True)
            if failure is not None:
                reason = context.redact(f"{type(failure).__name__}: {failure}")
                logger.warning("Run %s was not copied to %s: %s", context.execution_id, tracker.label, reason)

    async def get_execution_status(self, execution_id: UUID) -> dict[str, Any]:
        if execution_id not in self.active_executions:
            return await self._ended_execution_status(execution_id)

        context = self.active_executions[execution_id]
        return {
            "execution_id": execution_id,
            "status": context.status,
            "pipeline_name": context.pipeline.name,
            "completed_nodes": len(context.completed_nodes),
            "failed_nodes": len(context.failed_nodes),
            "total_nodes": len(context.pipeline.nodes),
            "progress": len(context.completed_nodes) / len(context.pipeline.nodes) * 100
            if context.pipeline.nodes else 0,
            "optimization": context.optimization_summary,
            "execution_plan": context.execution_plan,
            "generated_code_path": context.generated_code_path,
            "start_time": context.start_time.isoformat(),
            "end_time": context.end_time.isoformat() if context.end_time else None,
            "node_results": context.node_results,
            "errors": {node: context.redact(error) for node, error in context.errors.items()},
        }

    async def _ended_execution_status(self, execution_id: UUID) -> dict[str, Any]:
        """The status of a run this process no longer holds, from the run history (ISS-0603)."""
        run = await self.run_store.get(str(execution_id)) if self.run_store is not None else None
        if run is not None:
            done, failed, total = len(run.get("completed_nodes") or []), len(run.get("failed_nodes") or []), run["nodes"]
            return {
                "execution_id": execution_id,
                "status": run["status"],
                "pipeline_name": run.get("pipeline_name"),
                "completed_nodes": done,
                "failed_nodes": failed,
                "total_nodes": total,
                "progress": done / total * 100 if total else 0,
                "start_time": run.get("started_at"),
                "end_time": run.get("ended_at"),
                "errors": {s["node_id"]: s["error"] for s in run.get("steps") or [] if s.get("error")},
            }
        # Without run history only the saved state is left: say how its steps ended, never assume success.
        pipeline = await self.state_manager.load_state(execution_id)
        if pipeline is None:
            return {"error": "Execution not found"}
        steps = {node.status for node in pipeline.nodes.values()}
        if NodeStatus.FAILED in steps:
            status = "failed"
        else:
            status = "completed" if steps <= {NodeStatus.COMPLETED, NodeStatus.SKIPPED} else "cancelled"
        return {"execution_id": execution_id, "status": status, "pipeline_name": pipeline.name}

    async def cancel_execution(self, execution_id: UUID) -> bool:
        if execution_id in self.active_executions:
            context = self.active_executions[execution_id]
            if context.status == "running":
                # Steps that run in a thread (trainers) only see a stop through their control; cancelling the task
                # alone left them training to the end after the run was "cancelled" (ISS-0220).
                for node_id in context.pipeline.nodes:
                    controls.apply(node_key(execution_id, node_id), "stop")
                cancelled = self.pipeline_executor.cancel_pipeline(execution_id)
                if cancelled:
                    context.status = "cancelled"
                    for job_id, job in self._jobs.items():
                        if getattr(job, "execution_id", None) == execution_id:
                            job.mark_cancelled()
                            await manager.notify_job_update(str(job_id), {
                                "status": "cancelled",
                                "message": "Execution cancelled by user",
                            })
                            break
                    logger.info("Execution %s cancelled", execution_id)
                return cancelled
        return False

    # ==================== Pause / resume / stop ====================

    async def control_execution(self, execution_id: UUID, action: str) -> dict[str, Any]:
        """Pause or resume a whole pipeline (stop is cancel_execution)."""
        if action == "stop":
            ok = await self.cancel_execution(execution_id)
            return {"execution_id": str(execution_id), "action": action, "applied": ok}
        ctx = self.active_executions.get(execution_id)
        if ctx is None:
            await self._raise_not_active(execution_id, action)
            raise KeyError(f"Execution {execution_id} not found")
        if ctx.status not in ("running", "paused", "created", "pending"):
            raise RunNotActiveError(f"Execution is {ctx.status}; nothing to {action}")
        state = controls.apply(execution_key(execution_id), action)
        # Running steps that support it pause themselves; reflect that now.
        await self._emit_execution_update({
            "execution_id": str(execution_id),
            "message": "Pause requested: running steps pause where they can; no new step starts"
            if action == "pause" else "Resume requested",
            "level": "warning" if action == "pause" else "info",
        })
        return {"execution_id": str(execution_id), "action": action, "state": state}

    async def _raise_not_active(self, execution_id: UUID, action: str) -> None:
        """A run that is only in the run store (finished, or interrupted by a restart) is not 'not found' (ISS-0257)."""
        stored = await self.execution_snapshot(str(execution_id))
        if stored is not None:
            raise RunNotActiveError(f"Execution is {stored.get('status') or 'finished'}; nothing to {action}")

    async def delete_execution(self, execution_id: UUID) -> dict[str, Any]:
        """Remove a finished run and its records; returns its snapshot. Raises ``RunNotActiveError`` while it runs
        and ``KeyError`` for an unknown run (ISS-0257)."""
        ctx = self.active_executions.get(execution_id)
        if ctx is not None and ctx.status in ACTIVE_STATUSES:
            raise RunStillActiveError(f"Execution is {ctx.status}; stop it before deleting it")
        snapshot = await self.execution_snapshot(str(execution_id))
        if snapshot is None:
            raise KeyError(f"Execution {execution_id} not found")
        if ctx is None and snapshot.get("status") in ACTIVE_STATUSES and self.run_store is not None:
            logger.info("Deleting run %s that was left %s by a restart", execution_id, snapshot.get("status"))
        if self.run_store is not None:
            await self.run_store.delete(str(execution_id))
        self.active_executions.pop(execution_id, None)
        self._run_saved_at.pop(str(execution_id), None)
        for job_id in [j for j, job in self._jobs.items() if getattr(job, "execution_id", None) == execution_id]:
            self._jobs.pop(job_id, None)
        controls.clear_prefix(execution_key(execution_id))
        controls.clear_prefix(f"node:{execution_id}:")
        await self.state_manager.cleanup_checkpoints(execution_id)
        return snapshot

    def _graceful(self, node: PipelineNode) -> bool:
        """Whether stop asks the step to end itself (data collection keeps what it has; handlers with
        ``cooperative_stop`` clean up) rather than cancelling its task."""
        handler = getattr(self, "handlers", {}).get(node.type.value)
        return node.type.value in GRACEFUL_NODE_TYPES or bool(getattr(handler, "cooperative_stop", False))

    def _find_node(self, execution_id: UUID, node_id: str) -> tuple[ExecutionContext, PipelineNode]:
        ctx = self.active_executions.get(execution_id)
        if ctx is None:
            raise KeyError(f"Execution {execution_id} not found")
        node = ctx.pipeline.nodes.get(node_id)
        if node is None:
            raise KeyError(f"Step {node_id} not found in execution {execution_id}")
        return ctx, node

    async def control_node(self, execution_id: UUID, node_id: str, action: str) -> dict[str, Any]:
        """
        Pause, resume or stop one step. Data collection pauses/stops
        cooperatively (a stopped collection keeps its documents and the
        pipeline continues). Other steps: stop cancels a running step;
        pause holds a step that has not started yet.
        """
        if execution_id not in self.active_executions:
            await self._raise_not_active(execution_id, action)
        ctx = self.active_executions.get(execution_id)
        if ctx is not None and any(repeat.id == node_id for repeat in ctx.pipeline.repeats):
            return await self._control_repeat(ctx, execution_id, node_id, action)
        _ctx, node = self._find_node(execution_id, node_id)
        status = node.status.value if hasattr(node.status, "value") else str(node.status)
        if status in ("completed", "failed", "cancelled", "skipped"):
            raise ValueError(f"Step '{node.name}' is already {status}")
        graceful = self._graceful(node)
        running = self.pipeline_executor.is_node_running(execution_id, node_id)
        if action == "pause" and running and not getattr(getattr(self, "handlers", {}).get(node.type.value), "can_pause", True):
            raise ValueError(f"'{node.name}' cannot be paused while it runs; stop it and start it again")
        if action == "stop":
            self.pipeline_executor.stop_node(execution_id, node_id, graceful=graceful)
            keeps = node.type.value in GRACEFUL_NODE_TYPES
            note = ("Stopping: keeping what it collected so far" if keeps and running
                    else "Stopping at its next checkpoint" if graceful and running
                    else "Stopping" if running else "Will be skipped")
        else:
            controls.apply(node_key(execution_id, node_id), action)
            if action == "pause":
                note = ("Pausing" if graceful or not running
                        else "This step can't pause mid-run; the pause only holds steps that haven't started")
            else:
                note = "Resumed"
        await self._emit_execution_update({
            "execution_id": str(execution_id),
            "node_id": node_id,
            "message": f"{node.name}: {note}",
            "level": "warning" if action != "resume" else "info",
        }, job_id=str(node.job.job_id) if node.job is not None else None)
        return {"execution_id": str(execution_id), "node_id": node_id, "action": action,
                "running": running, "graceful": graceful, "note": note}

    async def _control_repeat(self, ctx: ExecutionContext, execution_id: UUID, repeat_id: str,
                              action: str) -> dict[str, Any]:
        """Pause, resume or stop a repeat as one step (D29 §11): its unfinished steps now, and later rounds."""
        controls.apply(node_key(execution_id, repeat_id), action)  # the executor gives it to new rounds
        done = (NodeStatus.COMPLETED, NodeStatus.FAILED, NodeStatus.CANCELLED, NodeStatus.SKIPPED)
        open_steps = [n.id for n in ctx.pipeline.nodes.values()
                      if (n.metadata.get(REPEAT_KEY) or {}).get("id") == repeat_id and n.status not in done]
        if not open_steps:
            raise ValueError("That repeat has already ended")
        applied = [await self.control_node(execution_id, node_id, action) for node_id in open_steps]
        return {"execution_id": str(execution_id), "node_id": repeat_id, "action": action,
                "running": any(a["running"] for a in applied), "graceful": all(a["graceful"] for a in applied),
                "note": f"{len(applied)} steps of the repeat: {action} requested"}

    async def control_job(self, job_id: UUID, action: str) -> dict[str, Any]:
        """Pause/resume/stop the step that runs a job (or a standalone job)."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        execution_id = getattr(job, "execution_id", None)
        node_id = getattr(job, "node_id", None)
        if execution_id and node_id and _to_uuid(execution_id) in self.active_executions:
            return await self.control_node(_to_uuid(execution_id), node_id, action)
        # Standalone job (not part of a pipeline run): only cooperative control.
        scope = step_scope(None, None, job_id)
        controls.apply(node_key(*scope), action)
        return {"job_id": str(job_id), "action": action}

    async def stop_job_if_running(self, job_id: UUID) -> bool:
        """Stop the step that runs ``job_id`` when its run is active; False when the job is unknown or already over."""
        job = self._jobs.get(job_id)
        execution_id = getattr(job, "execution_id", None) if job is not None else None
        node_id = getattr(job, "node_id", None) if job is not None else None
        if not (execution_id and node_id and _to_uuid(execution_id) in self.active_executions):
            return False
        await self.control_node(_to_uuid(execution_id), node_id, "stop")
        return True

    async def control_scraper(self, job_id: UUID, scraper_id: str, action: str) -> dict[str, Any]:
        """Pause/resume/stop one scraper of a data collection job."""
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"Job {job_id} not found")
        execution_id = getattr(job, "execution_id", None)
        scope = step_scope(execution_id, getattr(job, "node_id", None), job_id)
        state = controls.apply(scraper_key(*scope, scraper_id), action)
        if execution_id:
            await self._emit_execution_update({
                "execution_id": str(execution_id),
                "node_id": getattr(job, "node_id", None),
                "message": f"Scraper {scraper_id}: {action} requested",
                "level": "warning" if action != "resume" else "info",
            }, job_id=str(job_id))
        return {"job_id": str(job_id), "scraper_id": scraper_id, "action": action, "state": state}

    # ==================== Logs ====================

    async def get_execution_logs(
        self, execution_id: UUID, node_id: str = "*"
    ) -> list[str] | None:
        step = None if node_id in ("*", "", None) else node_id
        if step is not None and self.run_store is not None:  # stored lines keep their step (ISS-0061)
            return await self.run_store.logs(str(execution_id), step) or None
        logs = await self.state_manager.get_logs(execution_id)
        if not logs and self.run_store is not None:  # after a restart, or once the Redis copy expired
            logs = await self.run_store.logs(str(execution_id)) or None
        if logs and step is not None:  # live lines read "<time> - [level] [node] message"
            logs = [line for line in logs if f"] [{step}] " in str(line)]
        return logs

    async def knows_run(self, execution_id: UUID) -> bool:
        """Whether the run exists: held here, in the run history or in the saved state (ISS-0483)."""
        if execution_id in self.active_executions:
            return True
        if self.run_store is not None and await self.run_store.get(str(execution_id)) is not None:
            return True
        return await self.state_manager.load_state(execution_id) is not None

    async def get_execution_metrics(self, execution_id: UUID, node_id: str | None = None) -> dict[str, Any]:
        """Stored chart points of a run, ``{node_id: {metric: [[step, value], ...]}}`` (ISS-0004)."""
        if self.run_store is None:
            return {}
        await self._persist_run(execution_id, force=True)
        return await self.run_store.metrics(str(execution_id), node_id)

    async def list_artifacts(
        self, kind: str | None = None, limit: int = 100, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Outputs of stored runs (models, datasets, reports, endpoints), newest first."""
        if self.run_store is None:
            return []
        for execution_id in list(self.active_executions):
            await self._persist_run(execution_id, force=True)
        return await self.run_store.artifacts(kind, limit, project_id)

    async def lineage(
        self, uri: str, project_id: str | None = None, direction: str = "both", depth: int = 20
    ) -> dict[str, Any]:
        """What ``uri`` was made from and what was made from it, across stored runs (d16 §3)."""
        if self.run_store is None:
            return {"uri": uri, "nodes": [], "edges": []}
        for execution_id in list(self.active_executions):
            await self._persist_run(execution_id, force=True)
        return await self.run_store.lineage(uri, project_id, direction, depth)

    async def impact(self, uri: str, project_id: str | None = None, depth: int = 20) -> dict[str, Any]:
        """What was made from ``uri`` and whether each artifact is still up to date with its inputs (D22 §6.5)."""
        graph = await self.lineage(uri, project_id, "down", depth)
        sources = {e["src"] for e in graph["edges"]}  # only paths a run of the project recorded, never the caller's uri
        now = await asyncio.to_thread(lineage_status.current_hashes, sources)
        return await asyncio.to_thread(lineage_status.with_status, graph, now, lineage_status.contract_now)

    async def artifact_uri(self, uri: str, project_id: str | None = None) -> str | None:
        """The stored URI of an output a run of ``project_id`` recorded (``None`` if there is none)."""
        if self.run_store is None:
            return None
        for execution_id in list(self.active_executions):
            await self._persist_run(execution_id, force=True)
        return await self.run_store.artifact_uri(uri, project_id)

    async def path_projects(self, path: str) -> set[str]:
        """Projects whose runs produced ``path`` or a folder above it (ISS-0046)."""
        if self.run_store is None:
            return set()
        for execution_id in list(self.active_executions):
            await self._persist_run(execution_id, force=True)
        return await self.run_store.path_projects(path)

    async def execution_project(self, execution_id: Any) -> str | None:
        """The project a run belongs to, from memory or the run store; None for an unknown run."""
        try:
            ctx = self.active_executions.get(_to_uuid(execution_id))
        except ValueError:
            return None
        if ctx is not None:
            return ctx.project_id
        if self.run_store is None:
            return None
        stored = await self.run_store.get(str(execution_id))
        return str(stored.get("project_id") or DEFAULT_PROJECT) if stored else None

    async def execution_snapshot(self, execution_id: str) -> dict[str, Any] | None:
        """One run as ``/pipelines/executions`` lists it: live from memory, else from the run store; None if unknown."""
        try:
            ctx = self.active_executions.get(_to_uuid(execution_id))
        except ValueError:
            return None
        if ctx is not None:
            return self._execution_entry(ctx)
        if self.run_store is None:
            return None
        return await self.run_store.get(str(execution_id))

    # ==================== Notifications ====================

    async def _emit_execution_update(
        self,
        data: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> None:
        """
        Push a single execution_update frame to every connected WS client.

        `job_id` is attached to the payload when provided so the frontend
        can match the update back to a specific stage (stages are keyed by
        jobId in the UI, not by the backend's ephemeral node id).
        """
        execution_id = data.get("execution_id")
        if not execution_id:
            logger.warning("_emit_execution_update called without execution_id")
            return

        payload = {
            "timestamp": data.get("timestamp") or datetime.now(UTC).isoformat(),
            "level": data.get("level", "info"),
            **data,
        }
        if job_id:
            payload["job_id"] = str(job_id)
        ctx = self.active_executions.get(_to_uuid(execution_id))
        if ctx is not None:
            ctx.redact = await redactor_for(ctx.project_id)
            payload.update({k: ctx.redact(payload[k]) for k in ("message", "error") if isinstance(payload.get(k), str)})

        envelope = {
            "type": "execution_update",
            "execution_id": str(execution_id),
            "data": payload,
        }
        await self._persist_run(execution_id, force="pipeline_status" in payload)

        # Keep a server-side log so the Execution Logs tab works after a
        # page reload or for runs started from another client.
        if payload.get("message"):
            try:
                node = payload.get("node_id")
                prefix = f"[{payload['level']}]" + (f" [{node}]" if node else "")
                await self.state_manager.append_log(_to_uuid(execution_id), f"{prefix} {payload['message']}")
                if self.run_store is not None:
                    await self.run_store.append_log(
                        str(execution_id), str(payload["message"]), level=str(payload["level"]), node_id=node
                    )
            except Exception:
                logger.debug("Could not store execution log line", exc_info=True)

        logger.debug("Emitting execution update: %s", envelope)

        try:
            await manager.broadcast_to_all_clients(envelope)
        except Exception as e:
            logger.error("Failed to broadcast execution update: %s", e, exc_info=True)

    async def _broadcast_status(self, status_update: dict[str, Any]) -> None:
        """
        Legacy generic broadcaster. Kept for non-execution payloads
        (e.g. ad-hoc diagnostics). For execution updates prefer
        `_emit_execution_update` so the payload shape matches what the
        frontend expects.
        """
        logger.debug("Status update: %s", status_update)
        try:
            await manager.broadcast_to_all_clients(status_update)
        except Exception as e:
            logger.error("Failed to broadcast status update: %s", e, exc_info=True)

    async def _notify_execution_complete(self, execution_id: UUID, context: ExecutionContext) -> None:
        logger.info(
            "Execution %s complete: %d nodes succeeded",
            execution_id, len(context.completed_nodes),
        )

    async def _notify_execution_failed(self, execution_id: UUID, context: ExecutionContext) -> None:
        logger.error(
            "Execution %s failed: %d nodes failed",
            execution_id, len(context.failed_nodes),
        )

    # ==================== Statistics ====================

    async def get_statistics(
        self, job_type: str | None = None, user_id: str | None = None, project_id: str | None = None
    ) -> dict[str, Any]:
        """Counts of this process's jobs of ``job_type`` (all types when None) in the request's project."""
        jobs = self.list_jobs(job_type=job_type, user_id=user_id, limit=len(self._jobs) or 1, project_id=project_id)[
            "jobs"
        ]
        by_status = Counter(job.status for job in jobs)
        durations = [
            (job.completed_at - job.started_at).total_seconds()
            for job in jobs
            if job.status == JobStatus.COMPLETED and job.started_at and job.completed_at
        ]
        return {
            "total_jobs": len(jobs),
            "in_progress_jobs": by_status[JobStatus.RUNNING],
            "completed_jobs": by_status[JobStatus.COMPLETED],
            "failed_jobs": by_status[JobStatus.FAILED],
            "cancelled_jobs": by_status[JobStatus.CANCELLED],
            "removed_jobs": by_status[JobStatus.REMOVED],
            "average_duration": sum(durations) / len(durations) if durations else 0.0,
            "status": "success",
            "message": "Statistics retrieved successfully",
            "error": None,
            "tags": [],
        }

    # ==================== Lifecycle ====================

    async def start(self) -> None:
        if settings.ORCHESTRATION_BACKEND == "shared_memory":
            controls.enable_redis(settings.REDIS_URL)
            self.node_dispatcher = load_named(SHARED_MEMORY_DISPATCHER)()
            await self.node_dispatcher.start()
            self.pipeline_executor.set_node_dispatcher(self.node_dispatcher)
            self.pipeline_executor.set_preflight(self._check_model_input)  # workers have no run history to check
            logger.info("Pipeline nodes will run on shared-memory (Redis) workers")
        elif settings.ORCHESTRATION_BACKEND != "local":  # an execution backend an enabled plugin adds (D27 §5)
            from backend.core.platform.backends import execution_backend

            backend = execution_backend(settings.ORCHESTRATION_BACKEND)
            self.node_dispatcher = backend.make()
            await self.node_dispatcher.start()
            self.pipeline_executor.set_node_dispatcher(self.node_dispatcher)
            self.pipeline_executor.set_preflight(self._check_model_input)
            logger.info("Pipeline nodes will run on %s (a plugin's execution backend)", backend.label)
        await self.async_executor.start()
        try:
            store = RunStore(run_store_url())
            await store.start()
            await store.forget_placements(settings.COMPUTE_MACHINE_HISTORY_DAYS)  # machine history retention (D28)
            self.run_store = store
            get_quota_gate().bind_run_store(lambda: self.run_store)
        except (SQLAlchemyError, ImportError, OSError, ValueError) as exc:  # run without history rather than fail
            logger.error("Run store unavailable, run history will not survive a restart: %s", exc)
        logger.info("Pipeline orchestrator started")

    async def stop(self) -> None:
        await self.async_executor.stop()
        if self.run_store is not None:
            for execution_id in list(self.active_executions):
                await self._persist_run(execution_id, force=True)
            await self.run_store.close()
            self.run_store = None
        if self.node_dispatcher is not None:
            self.pipeline_executor.set_node_dispatcher(None)
            self.pipeline_executor.set_preflight(None)
            await self.node_dispatcher.stop()
            self.node_dispatcher = None
        logger.info("Pipeline orchestrator stopped")