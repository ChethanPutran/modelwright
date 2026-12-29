"""Durable pipeline-run history (ISS-0004, d16 migration step 1).

Executions live in the orchestrator's memory while they run; this store keeps a JSON snapshot of each one (the same
shape ``/pipelines/executions`` returns) so the Runs and Logs tabs survive a restart. It is a SQL table behind
SQLAlchemy's async engine: SQLite under ``RUNTIME_PATH`` by default, Postgres when ``RUN_STORE_URL`` says so
(``postgresql+asyncpg://user:password@host/db``).

Runs that were still going when the process stopped are marked ``interrupted`` at startup: their steps cannot be
resumed yet (d15).

Next to the snapshot, each save writes normalised rows: one per step (``pipeline_steps``), its chart points
(``step_metrics``) and outputs (``run_artifacts``); log lines go to ``step_logs`` as they are emitted. The schema is
managed by Alembic (``migrations/``, applied by ``start``); a database made before migrations existed is stamped at
revision 0001 first.
"""

from __future__ import annotations

import builtins
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    and_,
    case,
    delete,
    func,
    or_,
    select,
    update,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.platform.database.base import Base, changed_rows, create_engine, migrate_engine
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

UNFINISHED = ("created", "running", "paused", "pending")
UNFINISHED_STEPS = ("created", "pending", "queued", "running", "retrying", "paused")
FINISHED_STEPS = ("completed", "failed", "cancelled")
INTERRUPTED = "interrupted"


OUTPUT_KINDS = ("model_path", "output_path", "report_path", "endpoint", "checkpoint", "model_graph")


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    execution_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pipeline_name: Mapped[str] = mapped_column(String(255), default="")
    status: Mapped[str] = mapped_column(String(32), index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    snapshot: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT, index=True)
    run_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    __table_args__ = (Index("ix_pipeline_runs_started_at", "started_at"),)


class PipelineStep(Base):
    __tablename__ = "pipeline_steps"

    execution_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    type: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    progress: Mapped[float | None] = mapped_column(Float, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Where and when the step ran (D28 §4.3), from its snapshot: a machine's history is a query on these.
    machine_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    unit_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_pipeline_steps_type_status", "type", "status"),
        Index("ix_pipeline_steps_machine_ended", "machine_id", "ended_at"),
    )


class StepMetric(Base):
    __tablename__ = "step_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    execution_id: Mapped[str] = mapped_column(String(64))
    node_id: Mapped[str] = mapped_column(String(128))
    step: Mapped[float] = mapped_column(Float)
    name: Mapped[str] = mapped_column(String(64))
    value: Mapped[float] = mapped_column(Float)

    __table_args__ = (Index("ix_step_metrics_run_node", "execution_id", "node_id"),)


class StepLog(Base):
    __tablename__ = "step_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    execution_id: Mapped[str] = mapped_column(String(64), index=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    level: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class LineageEdge(Base):
    """One input of a step leading to one of its outputs (d16 §3 ``lineage_edges``)."""

    __tablename__ = "lineage_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    execution_id: Mapped[str] = mapped_column(String(64), index=True)
    node_id: Mapped[str] = mapped_column(String(128))
    src_kind: Mapped[str] = mapped_column(String(64))
    src_uri: Mapped[str] = mapped_column(Text, index=True)
    dst_kind: Mapped[str] = mapped_column(String(64))
    dst_uri: Mapped[str] = mapped_column(Text, index=True)
    relation: Mapped[str] = mapped_column(String(32))
    src_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)  # the input's content when the step ran
    step_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)  # D22 §5
    src_contract: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)  # D22 §6.2
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# Stored log levels as handlers wrote them, per level the Logs screen filters by (lower-cased).
LOG_LEVEL_SPELLINGS: dict[str, tuple[str, ...]] = {
    "debug": ("debug", "trace"),
    "info": ("info", "success", "notice"),
    "warning": ("warning", "warn"),
    "error": ("error", "critical", "fatal", "exception"),
}
LOG_LEVELS = tuple(LOG_LEVEL_SPELLINGS)


def log_level(raw: str) -> str:
    """A stored level as one of debug, info, warning, error (unknown ones count as info)."""
    lowered = (raw or "").lower()
    return next((level for level, spellings in LOG_LEVEL_SPELLINGS.items() if lowered in spellings), "info")


def _log_entry(row: StepLog) -> dict[str, Any]:
    return {
        "line": row.id,
        "timestamp": _iso(row.created_at),
        "level": log_level(row.level),
        "node_id": row.node_id,
        "message": row.message,
    }


LINEAGE_MAX_DEPTH = 20
LINEAGE_MAX_EDGES = 500


def _input_kinds() -> dict[str, str]:
    """Input field path -> the kind of artifact it takes (data, model, tokenizer, model_graph)."""
    from backend.core.pipeline.engine.artifact_resolver import INPUT_FIELDS

    return {path: kind for fields in INPUT_FIELDS.values() for path, kind, _required in fields}


def _relation(step_type: str, src_kind: str) -> str:
    if step_type == "model_deployment":
        return "deployed_from"
    if step_type in ("model_evaluation", "batch_inference"):
        return "evaluated_on" if step_type == "model_evaluation" else "predicted_with"
    if src_kind == "data" and step_type in ("model_training", "model_finetuning"):
        return "trained_on"
    return "derived_from"


# Display names, served with the data so the UI holds no copy (CLAUDE.md: backend-driven UI).
RELATION_LABELS = {
    "trained_on": "trained on",
    "derived_from": "derived from",
    "deployed_from": "deployed from",
    "evaluated_on": "evaluated on",
    "predicted_with": "predicted with",
    "promoted": "promoted from",
}
# Edges recorded by an action after the run (promoting a checkpoint), not derived from the step snapshot: saving the
# run again keeps them.
RECORDED_RELATIONS = ("promoted",)
CATEGORY_LABELS = {
    "data": "Datasets",
    "tokenizer": "Tokenizers",
    "model": "Models",
    "checkpoint": "Checkpoints",
    "predictions": "Predictions",
    "report": "Reports",
    "endpoint": "Endpoints",
    "model_graph": "Graph packages",
}


def category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category.replace("_", " ").capitalize())


_OUTPUT_KIND = {"model_path": "model", "report_path": "report", "endpoint": "endpoint", "model_graph": "model_graph"}


def _location(uri: str) -> str:
    """Where an artifact lives: ``local`` (a path under the runtime folder), ``s3`` (an object-store copy) or ``url``."""
    if uri.startswith("s3://"):
        return "s3"
    if "://" in uri:
        return "url"
    return "local"


DATA_STEP_TYPES = {"data_ingestion", "data_processing", "tokenization"}


def pipeline_kind(steps: list[dict[str, Any]]) -> str:
    """``data`` for a run of data steps only (a data pipeline: collect, clean, tokenize), else ``model``."""
    types = {str(step.get("type") or "") for step in steps}
    return "data" if types and types <= DATA_STEP_TYPES else "model"


# What kind of work a step does, by its node type (common/enums.py NodeType) or, for a run refused before it started,
# its stage id (the Builder's): the Runs screen filters by these. In the order a pipeline usually runs them.
STEP_KINDS: dict[str, str] = {
    **dict.fromkeys(
        (
            "data_ingestion",
            "data_collection",
            "data_processing",
            "preprocessing",
            "tokenization",
            "featurize",
            "data_pipeline",
            "dataset_import",
            "labeling_suggestions",
            "labeling_dataset_version",
        ),
        "data",
    ),
    **dict.fromkeys(("model_training", "training", "model_finetuning", "finetuning", "model_graph"), "train"),
    **dict.fromkeys(("model_evaluation", "evaluation"), "evaluate"),
    "optimization": "optimize",
    "release": "release",
    **dict.fromkeys(("model_deployment", "deployment"), "deploy"),
    "batch_inference": "inference",
}
RUN_KIND_ORDER = ("data", "train", "evaluate", "optimize", "release", "deploy", "inference", "other")


def run_kinds(steps: list[dict[str, Any]]) -> list[str]:
    """The kinds of work a run's steps do (``STEP_KINDS``; ``other`` for a custom step), each once, in pipeline order."""
    kinds = {STEP_KINDS.get(str(step.get("type") or ""), "other") for step in steps}
    return [kind for kind in RUN_KIND_ORDER if kind in kinds]


# Short variant notes of outputs, by optimization type (core/engines/ml/optimization/optimize.py SUPPORTED).
OPTIMIZATION_TAGS = {"quantization": "int8", "pruning": "pruned", "half_precision": "bf16", "onnx": "onnx"}


FINETUNING_TAGS = {"lora": "LoRA", "qlora": "QLoRA", "prompt_tuning": "prompt", "prefix_tuning": "prefix"}


def artifact_tag(step_type: str, settings: dict[str, Any] | None) -> str | None:
    """A short note on how an output differs from its kind ('int8', 'LoRA'), from the step's settings."""
    settings = settings or {}
    if step_type == "optimization":
        kind = str(settings.get("optimization_type") or "").lower().replace("-", "_")
        return OPTIMIZATION_TAGS.get(kind, kind or None)
    if step_type == "model_finetuning":
        return FINETUNING_TAGS.get(str(settings.get("strategy_type") or "").lower())
    return None


def artifact_label(uri: str) -> str:
    """An artifact's name for cards and lists: the last part of its path or URL ('dep-7f3a', 'fundus@v3')."""
    return uri.rstrip("/").rsplit("/", 1)[-1] or uri


def _parent(uri: str) -> str | None:
    """Where a source artifact lives (its folder, bucket or host), the detail of an input no step made."""
    head = uri.rstrip("/").rsplit("/", 1)[0]
    return head if head and head != uri.rstrip("/") and not head.endswith(":/") else None


def _output_kind(step_type: str, key: str) -> str:
    """The artifact kind of an output key, in the same words as input kinds (data, model, tokenizer, ...)."""
    if key == "output_path":
        return {"tokenization": "tokenizer", "batch_inference": "predictions"}.get(step_type, "data")
    return _OUTPUT_KIND.get(key, key)


def step_inputs(step: dict[str, Any]) -> dict[str, str]:
    """{input field: uri} of what a step snapshot read: the inputs wired from earlier steps, and those its settings name
    by path, which the snapshot holds only where they were hashed (ISS-0673). A path that was not hashed, such as a
    dataset name on the Hugging Face Hub, is not listed."""
    hashes = step.get("input_hashes")
    hashed = hashes.items() if isinstance(hashes, dict) else ()
    inputs = {field: entry.get("path") for field, entry in hashed if isinstance(entry, dict)}
    inputs.update(step.get("resolved_inputs") or {})
    return {field: uri for field, uri in inputs.items() if isinstance(uri, str) and uri}


def step_lineage(step: dict[str, Any]) -> list[tuple[str, str, str, str, str]]:
    """(src_kind, src_uri, dst_kind, dst_uri, relation) for every input -> output pair of a step snapshot."""
    kinds = _input_kinds()
    step_type = str(step.get("type") or "")
    read = step_inputs(step)
    inputs = [(kinds.get(field, "input"), uri) for field, uri in read.items()]
    settings = step.get("settings") or {}
    graph_id = settings.get("model_graph")
    if isinstance(graph_id, str) and graph_id:
        if step_type == "model_graph":
            inputs.append(("graph", f"graph:{graph_id}"))
        elif settings.get("graph_revision") and "config.graph_artifact" not in read:
            # A graph chosen in the settings, named as a Model graph step names the revision it hands on.
            inputs.append(("model_graph", f"{graph_id}@{settings['graph_revision']}"))
    outputs = [
        (_output_kind(step_type, kind), uri)
        for kind, uri in (step.get("outputs") or {}).items()
        if kind in OUTPUT_KINDS and kind != "checkpoint" and isinstance(uri, str) and uri
        # What a step only hands on is not made by it: the model an evaluation read, the graph a training step trained.
        # (A fine-tuning step may write over the model it read; that one it did make.)
        and not (step_type == "model_evaluation" and uri in read.values())
        and not (kind == "model_graph" and uri == graph_id)
    ]
    return [
        (src_kind, src, dst_kind, dst, _relation(step_type, src_kind))
        for src_kind, src in inputs
        for dst_kind, dst in outputs
        if src != dst
    ]


def step_input_contracts(step: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{input uri: contract} of the inputs of a step snapshot whose contract was read when it ran."""
    hashes = step.get("input_hashes") or {}
    found: dict[str, dict[str, Any]] = {}
    for field, uri in step_inputs(step).items():
        entry = hashes.get(field) if isinstance(hashes, dict) else None
        contract = entry.get("contract") if isinstance(entry, dict) else None
        if isinstance(contract, dict):
            found[uri] = contract
    return found


def step_input_hashes(step: dict[str, Any]) -> dict[str, str]:
    """{input uri: sha256} of the inputs of a step snapshot that were hashed when it ran."""
    hashes = step.get("input_hashes") or {}
    found: dict[str, str] = {}
    for field, uri in step_inputs(step).items():
        entry = hashes.get(field) if isinstance(hashes, dict) else None
        sha = entry.get("sha256") if isinstance(entry, dict) else None
        if isinstance(sha, str) and sha:
            found[uri] = sha
    return found


class JobRecord(Base):
    """One job's last known state (the Jobs list view, without its config): kept after a restart (ISS-0004)."""

    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    job_type: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), index=True)
    execution_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    user_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    progress: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    record: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


UNFINISHED_JOBS = ("pending", "queued", "running", "retrying", "paused")
INTERRUPTED_ERROR = "Interrupted by a server restart"
# Fields of the Jobs list view that are stored; configs are not (they may hold credentials).
JOB_RECORD_KEYS = (
    "job_id",
    "job_type",
    "name",
    "type",
    "status",
    "priority",
    "progress",
    "created_at",
    "updated_at",
    "started_at",
    "completed_at",
    "execution_id",
    "pipeline_id",
    "node_id",
    "user_id",
    "error",
    "metrics",
    "summary",
    "project_id",
)


class RemovedJob(Base):
    """A deployment or batch job the user removed (Alembic revision 0021): its step stays in the run history, but the
    Deployments and Batch screens, the registry and the metrics collector no longer count it (ISS-0262, ISS-0266)."""

    __tablename__ = "removed_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    kind: Mapped[str] = mapped_column(String(32))
    removed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class JobName(Base):
    """The name a user gave a batch job (Alembic revision 0023); the job's step is not changed (ISS-0266)."""

    __tablename__ = "job_names"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(120))
    renamed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DeploymentPolicy(Base):
    """Serving settings of a deployment changed after it was made (Alembic revision 0035, ISS-0552): they override the
    deployment step's settings wherever the step is read; the run keeps what it ran with."""

    __tablename__ = "deployment_policies"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    settings: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_by: Mapped[str] = mapped_column(String(255))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RunArtifact(Base):
    __tablename__ = "run_artifacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    execution_id: Mapped[str] = mapped_column(String(64), index=True)
    node_id: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(64), index=True)
    uri: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _in_projects(query: Any, projects: Sequence[str] | None) -> Any:
    """``query`` over pipeline_steps limited to the runs of ``projects`` (None = every project)."""
    if projects is None:
        return query
    return query.join(PipelineRun, PipelineRun.execution_id == PipelineStep.execution_id).where(
        PipelineRun.project_id.in_(list(projects))
    )


def step_placement_columns(step: dict[str, Any]) -> dict[str, Any]:
    """The ``pipeline_steps`` columns of a snapshot step's machine, unit and times (D28 §4.3)."""
    found = step.get("placement")
    placed: dict[str, Any] = found if isinstance(found, dict) else {}
    machine, unit = placed.get("machine_id"), placed.get("unit_id")
    return {
        "machine_id": str(machine)[:255] if machine else None,
        "unit_id": str(unit)[:255] if unit else None,
        "started_at": _parse_time(step.get("started_at")),
        "ended_at": _parse_time(step.get("ended_at")),
    }


class RunStore:
    """Async store of run snapshots. Failures are logged and never break a running pipeline."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine: AsyncEngine = create_engine(url)
        self._session = async_sessionmaker(self._engine, expire_on_commit=False)

    async def start(self) -> int:
        """Migrate the schema and mark runs left unfinished by a previous process; returns that count."""
        await migrate_engine(self._engine)
        async with self._session() as session, session.begin():
            for row in (await session.execute(select(PipelineRun).where(PipelineRun.status.in_(UNFINISHED)))).scalars():
                # The snapshot froze mid-run: its steps would read "running" and its pause "paused" for ever (ISS-0253).
                snapshot = dict(row.snapshot or {})
                steps = [
                    {**step, "status": "cancelled"} if step.get("status") in UNFINISHED_STEPS else step
                    for step in snapshot.get("steps") or []
                ]
                row.snapshot = {**snapshot, "steps": steps, "control": None}
                await self._save_steps(session, row.execution_id, steps)
            result = await session.execute(
                update(PipelineRun)
                .where(PipelineRun.status.in_(UNFINISHED))
                .values(status=INTERRUPTED, ended_at=datetime.now(UTC), updated_at=datetime.now(UTC))
            )
            jobs = await session.execute(
                update(JobRecord)
                .where(JobRecord.status.in_(UNFINISHED_JOBS))
                .values(status=INTERRUPTED, error=INTERRUPTED_ERROR, updated_at=datetime.now(UTC))
            )
        count = changed_rows(result) or 0
        if count:
            logger.warning("Marked %d run(s) from a previous server process as interrupted", count)
        if changed_rows(jobs):
            logger.warning("Marked %d job(s) from a previous server process as interrupted", changed_rows(jobs))
        await self._backfill_steps()
        return count

    async def _backfill_steps(self) -> None:
        """Give runs saved before the step tables existed their step, metric and artifact rows."""
        try:
            async with self._session() as session, session.begin():
                has_steps = select(PipelineStep.execution_id).where(
                    PipelineStep.execution_id == PipelineRun.execution_id
                )
                rows = (await session.execute(select(PipelineRun).where(~has_steps.exists()))).scalars().all()
                for row in rows:
                    await self._save_steps(session, row.execution_id, (row.snapshot or {}).get("steps") or [])
            if rows:
                logger.info("Filled step tables for %d stored run(s)", len(rows))
        except SQLAlchemyError as exc:
            logger.error("Could not fill the step tables from stored runs: %s", exc)

    async def close(self) -> None:
        await self._engine.dispose()

    async def save(self, snapshot: dict[str, Any]) -> None:
        """Insert or replace one run's snapshot (the dict ``list_executions`` produces)."""
        execution_id = str(snapshot.get("execution_id") or "")
        if not execution_id:
            return
        data = json.loads(json.dumps(snapshot, default=str))  # plain JSON: datetimes, UUIDs, enums
        try:
            async with self._session() as session, session.begin():
                row = await session.get(PipelineRun, execution_id)
                if row is None:
                    row = PipelineRun(execution_id=execution_id)
                    session.add(row)
                row.pipeline_name = str(data.get("pipeline_name") or "")[:255]
                row.status = str(data.get("status") or "created")[:32]
                row.started_at = _parse_time(data.get("started_at"))
                row.ended_at = _parse_time(data.get("ended_at"))
                row.error = data.get("error")
                row.project_id = str(data.get("project_id") or DEFAULT_PROJECT)[:64]
                number = data.get("run_number")
                row.run_number = number if isinstance(number, int) else None
                row.snapshot = data
                row.updated_at = datetime.now(UTC)
                await self._save_steps(session, execution_id, data.get("steps") or [])
        except SQLAlchemyError as exc:
            logger.error("Could not save run %s to the run store: %s", execution_id, exc)

    @staticmethod
    async def _save_steps(session: Any, execution_id: str, steps: list[dict[str, Any]]) -> None:
        """Replace the run's step, metric and artifact rows with what the snapshot says now."""
        now = datetime.now(UTC)
        for model in (PipelineStep, StepMetric, RunArtifact):
            await session.execute(delete(model).where(model.execution_id == execution_id))
        await session.execute(
            delete(LineageEdge).where(
                LineageEdge.execution_id == execution_id, LineageEdge.relation.not_in(RECORDED_RELATIONS)
            )
        )
        for step in steps:
            node_id = str(step.get("node_id") or "")[:128]
            if not node_id:
                continue
            progress = step.get("progress")
            session.add(
                PipelineStep(
                    execution_id=execution_id,
                    node_id=node_id,
                    name=str(step.get("name") or "")[:255],
                    type=str(step.get("type") or "")[:64],
                    status=str(step.get("status") or "")[:32],
                    job_id=step.get("job_id"),
                    progress=float(progress) if isinstance(progress, (int, float)) else None,
                    summary=step.get("summary"),
                    error=step.get("error"),
                    updated_at=now,
                    **step_placement_columns(step),
                )
            )
            for point in step.get("metric_series") or []:
                at = point.get("step")
                if not isinstance(at, (int, float)):
                    continue
                for name, value in point.items():
                    if name != "step" and isinstance(value, (int, float)) and not isinstance(value, bool):
                        session.add(
                            StepMetric(execution_id=execution_id, node_id=node_id, step=at, name=name[:64], value=value)
                        )
            stored = step.get("artifacts") or {}  # object-store copies (ARTIFACT_STORE=s3) are recorded too
            for kind, uri in [*(step.get("outputs") or {}).items(), *stored.items()]:
                if kind in OUTPUT_KINDS and isinstance(uri, str) and uri:
                    session.add(
                        RunArtifact(execution_id=execution_id, node_id=node_id, kind=kind, uri=uri, created_at=now)
                    )
            if step.get("status") == "completed":
                src_hashes = step_input_hashes(step)
                src_contracts = step_input_contracts(step)
                for src_kind, src, dst_kind, dst, relation in step_lineage(step):
                    session.add(
                        LineageEdge(
                            execution_id=execution_id,
                            node_id=node_id,
                            src_kind=src_kind,
                            src_uri=src,
                            dst_kind=dst_kind,
                            dst_uri=dst,
                            relation=relation,
                            src_sha256=src_hashes.get(src),
                            src_contract=src_contracts.get(src),
                            step_fingerprint=step.get("fingerprint"),
                            created_at=now,
                        )
                    )

    async def add_lineage_edge(
        self, execution_id: str, node_id: str, src: tuple[str, str], dst: tuple[str, str], relation: str
    ) -> None:
        """Record one edge made by an action after the run (``relation`` one of ``RECORDED_RELATIONS``);
        ``src`` and ``dst`` are (kind, uri)."""
        if relation not in RECORDED_RELATIONS:
            raise ValueError(f"Edges of relation {relation!r} are derived from the step snapshot, not recorded")
        async with self._session() as session, session.begin():
            session.add(
                LineageEdge(
                    execution_id=execution_id,
                    node_id=node_id,
                    src_kind=src[0],
                    src_uri=src[1],
                    dst_kind=dst[0],
                    dst_uri=dst[1],
                    relation=relation,
                    created_at=datetime.now(UTC),
                )
            )

    async def append_log(
        self, execution_id: str, message: str, level: str = "info", node_id: str | None = None
    ) -> None:
        try:
            async with self._session() as session, session.begin():
                session.add(
                    StepLog(
                        execution_id=str(execution_id),
                        node_id=node_id,
                        level=str(level)[:16],
                        message=message,
                        created_at=datetime.now(UTC),
                    )
                )
        except SQLAlchemyError as exc:
            logger.error("Could not store a log line of run %s: %s", execution_id, exc)

    async def logs(self, execution_id: str, node_id: str | None = None) -> list[str]:
        """Log lines in the format the Logs tab shows: ``<time> - [level] [node] message``."""
        query = select(StepLog).where(StepLog.execution_id == str(execution_id))
        if node_id:
            query = query.where(StepLog.node_id == node_id)
        async with self._session() as session:
            rows = (await session.execute(query.order_by(StepLog.id))).scalars()
            return [
                f"{_iso(r.created_at)} - [{r.level}]" + (f" [{r.node_id}]" if r.node_id else "") + f" {r.message}"
                for r in rows
            ]

    def _log_query(self, execution_id: str, node_id: str | None, levels: Sequence[str] | None) -> Any:
        query = select(StepLog).where(StepLog.execution_id == str(execution_id))
        if node_id:
            query = query.where(StepLog.node_id == node_id)
        if levels:
            raw = [spelling for level in levels for spelling in LOG_LEVEL_SPELLINGS.get(level, (level,))]
            query = query.where(func.lower(StepLog.level).in_(raw))
        return query

    async def log_entries(
        self,
        execution_id: str,
        node_id: str | None = None,
        levels: Sequence[str] | None = None,
        after: int | None = None,
        before: int | None = None,
        around: int | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """One page of structured log lines (``line`` is the stored row id, stable within the run).

        ``after`` pages forward, ``before`` backward, ``around`` centres the page on a line (jump to a search match).
        Returns ``{"items", "total", "has_more_after", "has_more_before"}``.
        """
        base = self._log_query(execution_id, node_id, levels)
        async with self._session() as session:
            total = (await session.execute(select(func.count()).select_from(base.subquery()))).scalar_one()
            if around is not None:
                half = limit // 2
                up = await session.execute(base.where(StepLog.id < around).order_by(StepLog.id.desc()).limit(half))
                down = await session.execute(base.where(StepLog.id >= around).order_by(StepLog.id).limit(limit - half))
                rows = list(reversed(list(up.scalars()))) + list(down.scalars())
            elif before is not None:
                result = await session.execute(base.where(StepLog.id < before).order_by(StepLog.id.desc()).limit(limit))
                rows = list(reversed(list(result.scalars())))
            else:
                if after is not None:
                    base = base.where(StepLog.id > after)
                rows = list((await session.execute(base.order_by(StepLog.id).limit(limit))).scalars())
            first, last = (rows[0].id, rows[-1].id) if rows else (None, None)
            more_after = more_before = False
            if rows:
                check = self._log_query(execution_id, node_id, levels)
                more_after = (await session.execute(check.where(StepLog.id > last).limit(1))).first() is not None
                more_before = (await session.execute(check.where(StepLog.id < first).limit(1))).first() is not None
        return {
            "items": [_log_entry(r) for r in rows],
            "total": total,
            "has_more_after": more_after,
            "has_more_before": more_before,
        }

    async def log_search(
        self,
        execution_id: str,
        text: str,
        node_id: str | None = None,
        levels: Sequence[str] | None = None,
        cap: int = 1000,
    ) -> tuple[list[int], bool]:
        """Line numbers whose message contains ``text`` (case-insensitive), in order; True when cut at ``cap``."""
        escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        query = (
            self._log_query(execution_id, node_id, levels)
            .with_only_columns(StepLog.id)
            .where(func.lower(StepLog.message).like(f"%{escaped.lower()}%", escape="\\"))
            .order_by(StepLog.id)
            .limit(cap + 1)
        )
        async with self._session() as session:
            lines = list((await session.execute(query)).scalars())
        return lines[:cap], len(lines) > cap

    async def last_log_entries(self, execution_id: str, node_id: str | None, limit: int) -> list[dict[str, Any]]:
        """The step's last ``limit`` log lines, oldest first (the failure screen's excerpt)."""
        query = self._log_query(execution_id, node_id, None).order_by(StepLog.id.desc()).limit(limit)
        async with self._session() as session:
            rows = list((await session.execute(query)).scalars())
        return [_log_entry(r) for r in reversed(rows)]

    async def log_summary(self, execution_id: str) -> list[dict[str, Any]]:
        """Per step (``node_id`` None for run-level lines): line, warning and error counts."""
        level = func.lower(StepLog.level)
        query = (
            select(
                StepLog.node_id,
                func.count(),
                func.sum(case((level.in_(LOG_LEVEL_SPELLINGS["warning"]), 1), else_=0)),
                func.sum(case((level.in_(LOG_LEVEL_SPELLINGS["error"]), 1), else_=0)),
            )
            .where(StepLog.execution_id == str(execution_id))
            .group_by(StepLog.node_id)
            .order_by(func.min(StepLog.id))
        )
        async with self._session() as session:
            rows = (await session.execute(query)).all()
        return [
            {"node_id": node, "lines": int(n), "warnings": int(w or 0), "errors": int(e or 0)} for node, n, w, e in rows
        ]

    async def metrics(self, execution_id: str, node_id: str | None = None) -> dict[str, dict[str, list[list[float]]]]:
        """``{node_id: {metric: [[step, value], ...]}}`` for one run."""
        query = select(StepMetric).where(StepMetric.execution_id == str(execution_id))
        if node_id:
            query = query.where(StepMetric.node_id == node_id)
        out: dict[str, dict[str, list[list[float]]]] = {}
        async with self._session() as session:
            for r in (await session.execute(query.order_by(StepMetric.id))).scalars():
                out.setdefault(r.node_id, {}).setdefault(r.name, []).append([r.step, r.value])
        return out

    async def artifacts(
        self, kind: str | None = None, limit: int = 100, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Outputs of stored runs, newest first, with the step that made them."""
        query = (
            select(RunArtifact, PipelineStep, PipelineRun)
            .join(
                PipelineStep,
                (PipelineStep.execution_id == RunArtifact.execution_id) & (PipelineStep.node_id == RunArtifact.node_id),
            )
            .join(PipelineRun, PipelineRun.execution_id == RunArtifact.execution_id)
        )
        if kind:
            query = query.where(RunArtifact.kind == kind)
        if project_id is not None:
            query = query.where(PipelineRun.project_id == project_id)
        query = query.order_by(PipelineRun.started_at.desc(), RunArtifact.id).limit(limit)
        async with self._session() as session:
            return [
                {
                    "execution_id": art.execution_id,
                    "pipeline_name": run.pipeline_name,
                    "node_id": art.node_id,
                    "step_name": step.name,
                    "step_type": step.type,
                    "step_status": step.status,
                    "kind": art.kind,
                    # dataset, tokenizer, model, report, endpoint, predictions, model_graph: what the Artifacts tab groups by
                    "category": _output_kind(step.type, art.kind),
                    "category_label": category_label(_output_kind(step.type, art.kind)),
                    "location": _location(art.uri),
                    "uri": art.uri,
                    "started_at": _iso(run.started_at),
                    "run_number": run.run_number,
                    "tag": artifact_tag(
                        step.type,
                        next(
                            (
                                s.get("settings")
                                for s in (run.snapshot or {}).get("steps") or []
                                if s.get("node_id") == art.node_id
                            ),
                            None,
                        ),
                    ),
                }
                for art, step, run in (await session.execute(query)).all()
            ]

    async def steps(
        self,
        step_types: Sequence[str] | None = None,
        project_id: str | None = None,
        job_id: str | None = None,
        limit: int = 200,
        include_removed: bool = True,
    ) -> list[dict[str, Any]]:
        """Stored steps, newest run first: the step's snapshot plus ``execution_id``, ``run_number``, ``project_id``,
        ``pipeline_name`` and ``run_started_at`` of its run. Filters by step type, project and job id;
        ``include_removed=False`` leaves out the steps of removed deployments (``mark_job_removed``)."""
        query = select(PipelineStep, PipelineRun).join(
            PipelineRun, PipelineRun.execution_id == PipelineStep.execution_id
        )
        if step_types:
            query = query.where(PipelineStep.type.in_(list(step_types)))
        if project_id is not None:
            query = query.where(PipelineRun.project_id == project_id)
        if job_id is not None:
            query = query.where(PipelineStep.job_id == job_id)
        if not include_removed:
            query = query.where(
                or_(PipelineStep.job_id.is_(None), PipelineStep.job_id.not_in(select(RemovedJob.job_id)))
            )
        query = query.order_by(PipelineRun.started_at.desc(), PipelineStep.node_id).limit(limit)
        async with self._session() as session:
            return [_step_view(step, run) for step, run in (await session.execute(query)).all()]

    async def step_counts_on(
        self, machine_id: str, since: datetime, projects: Sequence[str] | None = None
    ) -> dict[str, int]:
        """How many steps that ran on the machine ended since ``since``, per status (completed, failed, cancelled);
        with ``projects``, only the steps of those projects' runs."""
        query = (
            select(PipelineStep.status, func.count())
            .where(
                PipelineStep.machine_id == machine_id,
                PipelineStep.ended_at >= since,
                PipelineStep.status.in_(FINISHED_STEPS),
            )
            .group_by(PipelineStep.status)
        )
        async with self._session() as session:
            rows = (await session.execute(_in_projects(query, projects))).all()
            return {str(status): int(n) for status, n in rows}

    async def ran_on(self, machine_id: str, projects: Sequence[str] | None = None) -> bool:
        """Whether a stored step names the machine (it may have been forgotten since); with ``projects``, a step of
        one of those projects' runs."""
        query = select(PipelineStep.execution_id).where(PipelineStep.machine_id == machine_id).limit(1)
        async with self._session() as session:
            return (await session.execute(_in_projects(query, projects))).first() is not None

    async def forget_placements(self, days: int) -> int:
        """Clear where steps that ended more than ``days`` days ago ran (machine history retention, D28 §7); the steps
        and their runs stay. ``days`` 0 keeps everything. Returns how many steps were changed."""
        if days <= 0:
            return 0
        cutoff = datetime.now(UTC) - timedelta(days=days)
        async with self._session() as session, session.begin():
            result = await session.execute(
                update(PipelineStep)
                .where(PipelineStep.machine_id.is_not(None), PipelineStep.ended_at < cutoff)
                .values(machine_id=None, unit_id=None)
            )
        count = changed_rows(result) or 0
        if count:
            logger.info("Forgot the machine of %d step(s) that ended more than %d days ago", count, days)
        return count

    async def machine_steps(
        self,
        machine_id: str,
        statuses: Sequence[str] = FINISHED_STEPS,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
        after: tuple[datetime, str, str] | None = None,
        projects: Sequence[str] | None = None,
    ) -> builtins.list[dict[str, Any]]:
        """Finished steps that ran on the machine, the last to end first (D28 §4.2). ``after`` is the
        ``(ended_at, execution_id, node_id)`` of the last step of the previous page; ``projects`` keeps the steps of
        those projects' runs only."""
        query = (
            select(PipelineStep, PipelineRun)
            .join(PipelineRun, PipelineRun.execution_id == PipelineStep.execution_id)
            .where(
                PipelineStep.machine_id == machine_id,
                PipelineStep.ended_at.is_not(None),
                PipelineStep.status.in_(list(statuses)),
            )
        )
        if projects is not None:
            query = query.where(PipelineRun.project_id.in_(list(projects)))
        if since is not None:
            query = query.where(PipelineStep.ended_at >= since)
        if until is not None:
            query = query.where(PipelineStep.ended_at < until)
        if after is not None:
            ended, execution_id, node_id = after
            query = query.where(
                or_(
                    PipelineStep.ended_at < ended,
                    and_(
                        PipelineStep.ended_at == ended,
                        or_(
                            PipelineStep.execution_id > execution_id,
                            and_(PipelineStep.execution_id == execution_id, PipelineStep.node_id > node_id),
                        ),
                    ),
                )
            )
        query = query.order_by(
            PipelineStep.ended_at.desc(), PipelineStep.execution_id, PipelineStep.node_id
        ).limit(limit)
        async with self._session() as session:
            return [
                {
                    "execution_id": step.execution_id,
                    "node_id": step.node_id,
                    "name": step.name,
                    "type": step.type,
                    "status": step.status,
                    "error": step.error,
                    "unit_id": step.unit_id,
                    "started_at": _aware(step.started_at),
                    "ended_at": _aware(step.ended_at),
                    "project_id": run.project_id,
                    "run_number": run.run_number,
                }
                for step, run in (await session.execute(query)).all()
            ]

    async def mark_job_removed(self, job_id: str, project_id: str, kind: str) -> None:
        """Record that the deployment or batch job (``kind``) of ``job_id`` was removed (idempotent)."""
        async with self._session() as session, session.begin():
            if await session.get(RemovedJob, job_id) is None:
                session.add(RemovedJob(job_id=job_id, project_id=project_id, kind=kind, removed_at=datetime.now(UTC)))

    async def set_job_name(self, job_id: str, project_id: str, name: str) -> None:
        """Give the job a name (replacing an earlier one)."""
        async with self._session() as session, session.begin():
            row = await session.get(JobName, job_id)
            if row is None:
                session.add(JobName(job_id=job_id, project_id=project_id, name=name, renamed_at=datetime.now(UTC)))
            else:
                row.name, row.renamed_at = name, datetime.now(UTC)

    async def set_deployment_policy(self, job_id: str, project_id: str, settings: dict[str, Any], user: str) -> None:
        """Keep ``settings`` as the deployment's changed serving settings (replacing earlier ones)."""
        async with self._session() as session, session.begin():
            row = await session.get(DeploymentPolicy, job_id)
            now = datetime.now(UTC)
            if row is None:
                session.add(
                    DeploymentPolicy(job_id=job_id, project_id=project_id, settings=settings, updated_by=user, updated_at=now)
                )
            else:
                row.settings, row.updated_by, row.updated_at = settings, user, now

    async def deployment_policies(self, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        """The changed serving settings of those deployments (deployments never changed are absent)."""
        if not job_ids:
            return {}
        async with self._session() as session:
            rows = (await session.execute(select(DeploymentPolicy).where(DeploymentPolicy.job_id.in_(job_ids)))).scalars()
            return {row.job_id: dict(row.settings) for row in rows}

    async def job_names(self, job_ids: list[str]) -> dict[str, str]:
        """The names users gave to those jobs (jobs never renamed are absent)."""
        if not job_ids:
            return {}
        async with self._session() as session:
            rows = (await session.execute(select(JobName).where(JobName.job_id.in_(job_ids)))).scalars().all()
        return {r.job_id: r.name for r in rows}

    async def is_job_removed(self, job_id: str) -> bool:
        async with self._session() as session:
            return await session.get(RemovedJob, job_id) is not None

    async def artifact_steps(self, uri: str, project_id: str | None = None) -> list[dict[str, Any]]:
        """The steps that recorded ``uri`` as an output (newest run first), in the shape ``steps`` returns."""
        query = (
            select(PipelineStep, PipelineRun)
            .join(PipelineRun, PipelineRun.execution_id == PipelineStep.execution_id)
            .join(
                RunArtifact,
                (RunArtifact.execution_id == PipelineStep.execution_id) & (RunArtifact.node_id == PipelineStep.node_id),
            )
            .where(RunArtifact.uri == uri)
            .order_by(PipelineRun.started_at.desc())
        )
        if project_id is not None:
            query = query.where(PipelineRun.project_id == project_id)
        async with self._session() as session:
            rows = (await session.execute(query)).all()
        seen: set[tuple[str, str]] = set()  # a step may record one path under two output keys
        found = []
        for step, run in rows:
            if (step.execution_id, step.node_id) not in seen:
                seen.add((step.execution_id, step.node_id))
                found.append(_step_view(step, run))
        return found

    async def artifact_counts(self, project_id: str | None = None) -> dict[str, int]:
        """Number of distinct artifacts per category (``_output_kind``) among the project's stored runs."""
        query = (
            select(PipelineStep.type, RunArtifact.kind, RunArtifact.uri)
            .join(
                PipelineStep,
                (PipelineStep.execution_id == RunArtifact.execution_id) & (PipelineStep.node_id == RunArtifact.node_id),
            )
            .join(PipelineRun, PipelineRun.execution_id == RunArtifact.execution_id)
            .distinct()
        )
        if project_id is not None:
            query = query.where(PipelineRun.project_id == project_id)
        counts: dict[str, set[str]] = {}
        async with self._session() as session:
            for step_type, kind, uri in (await session.execute(query)).all():
                counts.setdefault(_output_kind(step_type, kind), set()).add(uri)
        return {category: len(uris) for category, uris in counts.items()}

    async def artifact_uri(self, uri: str, project_id: str | None = None) -> str | None:
        """The stored URI of an artifact a run of ``project_id`` recorded, or None: callers open what the store holds,
        never the string a request sent."""
        query = (
            select(RunArtifact.uri)
            .join(PipelineRun, PipelineRun.execution_id == RunArtifact.execution_id)
            .where(RunArtifact.uri == uri)
            .limit(1)
        )
        if project_id is not None:
            query = query.where(PipelineRun.project_id == project_id)
        async with self._session() as session:
            found = (await session.execute(query)).scalar_one_or_none()
        return str(found) if found is not None else None

    async def path_projects(self, path: str) -> set[str]:
        """Projects of the runs whose recorded outputs contain ``path`` (the output itself or a folder above it)."""
        candidates = [path, *(str(p) for p in Path(path).parents)]
        query = (
            select(PipelineRun.project_id)
            .join(RunArtifact, RunArtifact.execution_id == PipelineRun.execution_id)
            .where(RunArtifact.uri.in_(candidates))
            .distinct()
        )
        async with self._session() as session:
            return {str(p) for p in (await session.execute(query)).scalars()}

    async def lineage(
        self, uri: str, project_id: str | None = None, direction: str = "both", depth: int = LINEAGE_MAX_DEPTH
    ) -> dict[str, Any]:
        """The lineage graph around ``uri``: what it was made from (up) and what was made from it (down).

        Walks stored edges breadth first, ``depth`` hops at most, only through runs of ``project_id`` (all when
        None). Returns ``{"nodes": [{"uri", "kind", "label", "detail"}], "edges": [{"src", "dst", "relation",
        "execution_id", "node_id", "step_name", "pipeline_name", "started_at", "run_number", "run_ended_at",
        "run_steps", "pipeline_kind"}]}``. A node's ``detail`` is the summary of the step that made it, or for an input no step made,
        where it lives."""
        depth = max(1, min(depth, LINEAGE_MAX_DEPTH))
        kinds: dict[str, str] = {}
        details: dict[str, str] = {}  # an artifact's one-line summary, from the step that made it
        edges: dict[int, dict[str, Any]] = {}
        base = (
            select(LineageEdge, PipelineRun, PipelineStep)
            .join(PipelineRun, PipelineRun.execution_id == LineageEdge.execution_id)
            .join(
                PipelineStep,
                (PipelineStep.execution_id == LineageEdge.execution_id) & (PipelineStep.node_id == LineageEdge.node_id),
                isouter=True,
            )
        )
        if project_id is not None:
            base = base.where(PipelineRun.project_id == project_id)
        async with self._session() as session:
            for upstream in (True, False):
                if direction not in ("both", "up" if upstream else "down"):
                    continue
                frontier, seen = {uri}, {uri}
                for _ in range(depth):
                    if not frontier or len(edges) >= LINEAGE_MAX_EDGES:
                        break
                    near = LineageEdge.dst_uri if upstream else LineageEdge.src_uri
                    rows = (await session.execute(base.where(near.in_(frontier)))).all()
                    frontier = set()
                    for edge, run, step in rows:
                        for end, kind in ((edge.src_uri, edge.src_kind), (edge.dst_uri, edge.dst_kind)):
                            # A text model's folder is its training step's data output as well; it is a model.
                            if kind == "model" or end not in kinds:
                                kinds[end] = kind
                        if step is not None and step.summary:
                            details.setdefault(edge.dst_uri, step.summary)
                        edges[edge.id] = {
                            "src": edge.src_uri,
                            "dst": edge.dst_uri,
                            "relation": edge.relation,
                            "relation_label": RELATION_LABELS.get(edge.relation, edge.relation.replace("_", " ")),
                            "src_sha256": edge.src_sha256,
                            "src_contract": edge.src_contract,
                            "fingerprint": edge.step_fingerprint,
                            "execution_id": edge.execution_id,
                            "node_id": edge.node_id,
                            "step_name": step.name if step else edge.node_id,
                            "pipeline_name": run.pipeline_name,
                            "started_at": _iso(run.started_at),
                            "run_number": run.run_number,
                            "run_ended_at": _iso(run.ended_at),
                            "run_steps": len((run.snapshot or {}).get("steps") or []),
                            "pipeline_kind": pipeline_kind((run.snapshot or {}).get("steps") or []),
                        }
                        far = edge.src_uri if upstream else edge.dst_uri
                        if far not in seen:
                            seen.add(far)
                            frontier.add(far)
        kinds.setdefault(uri, "unknown")
        return {
            "uri": uri,
            "nodes": [
                {"uri": u, "kind": k, "label": artifact_label(u), "detail": details.get(u) or _parent(u)}
                for u, k in kinds.items()
            ],
            "edges": list(edges.values())[:LINEAGE_MAX_EDGES],
        }

    async def list(
        self, limit: int = 20, exclude: set[str] | None = None, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Stored snapshots, newest first, skipping ``exclude`` (runs the caller already has in memory).

        ``project_id`` keeps one project's runs; None keeps all."""
        exclude = exclude or set()
        query = select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(limit + len(exclude))
        if project_id is not None:
            query = query.where(PipelineRun.project_id == project_id)
        try:
            async with self._session() as session:
                rows = await session.execute(query)
                runs = []
                for row in rows.scalars():
                    if row.execution_id in exclude:
                        continue
                    runs.append(
                        {
                            **row.snapshot,
                            "status": row.status,
                            "ended_at": _iso(row.ended_at),
                            "control": None,
                            "stored": True,
                            "project_id": row.project_id,
                        }
                    )
                return runs[:limit]
        except SQLAlchemyError as exc:
            logger.error("Could not read the run store: %s", exc)
            return []

    async def max_run_number(self, project_id: str) -> int:
        """The highest run number among the project's stored runs (0 when there are none)."""
        query = select(func.max(PipelineRun.run_number)).where(PipelineRun.project_id == project_id)
        async with self._session() as session:
            return int((await session.execute(query)).scalar_one_or_none() or 0)

    async def runs_with_step(
        self, step_type: str, project_id: str, limit: int = 200
    ) -> builtins.list[dict[str, Any]]:
        """Snapshots of the project's runs that have a step of ``step_type``, newest first."""
        has_step = select(PipelineStep.execution_id).where(
            (PipelineStep.execution_id == PipelineRun.execution_id) & (PipelineStep.type == step_type)
        )
        query = (
            select(PipelineRun)
            .where(has_step.exists() & (PipelineRun.project_id == project_id))
            .order_by(PipelineRun.started_at.desc())
            .limit(limit)
        )
        async with self._session() as session:
            return [
                {**row.snapshot, "status": row.status, "project_id": row.project_id}
                for row in (await session.execute(query)).scalars()
            ]

    async def runs_between(self, start: datetime, end: datetime) -> builtins.list[dict[str, Any]]:
        """Snapshots of every project's runs that were active in [start, end) (started before ``end`` and not ended
        before ``start``), for the compute cost report."""
        query = select(PipelineRun).where(
            PipelineRun.started_at.is_not(None),
            PipelineRun.started_at < end,
            (PipelineRun.ended_at.is_(None)) | (PipelineRun.ended_at >= start),
        )
        async with self._session() as session:
            return [
                {**row.snapshot, "status": row.status, "project_id": row.project_id, "ended_at": _iso(row.ended_at)}
                for row in (await session.execute(query)).scalars()
            ]

    async def count_runs(self, project_id: str) -> int:
        """How many runs the project has stored (the sidebar's Runs count)."""
        query = select(func.count()).select_from(PipelineRun).where(PipelineRun.project_id == project_id)
        async with self._session() as session:
            return int((await session.execute(query)).scalar_one())

    async def count_artifacts(self, project_id: str) -> int:
        """How many outputs the project's runs recorded (the Artifacts count)."""
        query = (
            select(func.count())
            .select_from(RunArtifact)
            .join(PipelineRun, PipelineRun.execution_id == RunArtifact.execution_id)
            .where(PipelineRun.project_id == project_id)
        )
        async with self._session() as session:
            return int((await session.execute(query)).scalar_one())

    async def get(self, execution_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = await session.get(PipelineRun, execution_id)
            if row is None:
                return None
            return {
                **row.snapshot,
                "status": row.status,
                "ended_at": _iso(row.ended_at) or (row.snapshot or {}).get("ended_at"),
                "stored": True,
                "project_id": row.project_id,
            }

    async def save_jobs(self, records: Sequence[dict[str, Any]]) -> None:
        """Insert or replace job records (the Jobs list view); only ``JOB_RECORD_KEYS`` are kept."""
        if not records:
            return
        try:
            async with self._session() as session, session.begin():
                for data in records:
                    job_id = str(data.get("job_id") or "")
                    if not job_id:
                        continue
                    record = {k: data[k] for k in JOB_RECORD_KEYS if k in data}
                    row = await session.get(JobRecord, job_id)
                    if row is None:
                        row = JobRecord(
                            job_id=job_id, created_at=_parse_time(data.get("created_at")) or datetime.now(UTC)
                        )
                        session.add(row)
                    progress = data.get("progress")
                    row.project_id = str(data.get("project_id") or DEFAULT_PROJECT)[:64]
                    row.job_type = str(data.get("job_type") or "")[:64]
                    row.status = str(data.get("status") or "pending")[:32]
                    row.execution_id = str(data["execution_id"])[:64] if data.get("execution_id") else None
                    row.node_id = str(data["node_id"])[:128] if data.get("node_id") else None
                    row.user_id = str(data["user_id"])[:255] if data.get("user_id") else None
                    row.progress = float(progress) if isinstance(progress, (int, float)) else None
                    row.error = data.get("error")
                    row.record = record
                    row.updated_at = datetime.now(UTC)
        except SQLAlchemyError as exc:
            logger.error("Could not save %d job(s) to the run store: %s", len(records), exc)

    async def list_jobs(
        self,
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
        exclude: set[str] | None = None,
    ) -> Sequence[dict[str, Any]]:
        """Stored job records, newest first, skipping ``exclude`` (jobs the caller has in memory)."""
        exclude = exclude or set()
        query = select(JobRecord).order_by(JobRecord.created_at.desc()).limit(limit + len(exclude))
        if project_id is not None:
            query = query.where(JobRecord.project_id == project_id)
        if status:
            query = query.where(JobRecord.status == status)
        try:
            async with self._session() as session:
                rows = (await session.execute(query)).scalars().all()
        except SQLAlchemyError as exc:
            logger.error("Could not read jobs from the run store: %s", exc)
            return []
        return [_job_view(row) for row in rows if row.job_id not in exclude][:limit]

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = await session.get(JobRecord, job_id)
        return _job_view(row) if row is not None else None

    async def delete(self, execution_id: str) -> bool:
        async with self._session() as session, session.begin():
            await session.execute(delete(JobRecord).where(JobRecord.execution_id == execution_id))
            for model in (PipelineStep, StepMetric, StepLog, RunArtifact, LineageEdge):
                await session.execute(delete(model).where(model.execution_id == execution_id))
            result = await session.execute(delete(PipelineRun).where(PipelineRun.execution_id == execution_id))
        return bool(changed_rows(result))


def _step_view(step: PipelineStep, run: PipelineRun) -> dict[str, Any]:
    """A stored step: its snapshot in the run, the step row's state, and the run it belongs to."""
    steps: list[dict[str, Any]] = (run.snapshot or {}).get("steps") or []
    snapshot: dict[str, Any] = next((s for s in steps if str(s.get("node_id")) == step.node_id), {})
    return {
        **snapshot,
        "node_id": step.node_id,
        "name": step.name,
        "type": step.type,
        "status": step.status,
        "job_id": step.job_id,
        "summary": step.summary,
        "error": step.error,
        "execution_id": run.execution_id,
        "run_number": run.run_number,
        "project_id": run.project_id,
        "pipeline_name": run.pipeline_name,
        "run_started_at": _iso(run.started_at),
        "run_status": run.status,
    }


def _job_view(row: JobRecord) -> dict[str, Any]:
    """A stored job in the shape of the live Jobs list (status and project from the row, which start() may change)."""
    return {
        **row.record,
        "job_id": row.job_id,
        "id": row.job_id,
        "status": row.status,
        "project_id": row.project_id,
        "control": None,
        "stored": True,
        **({"error": row.error} if row.error else {}),  # e.g. "Interrupted by a server restart" set at start()
    }


def _aware(value: datetime | None) -> datetime | None:
    """A stored time with its zone (SQLite returns UTC times without one, ISS-0075)."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _iso(value: datetime | None) -> str | None:
    """ISO time with its zone. Times are stored in UTC; SQLite returns them without a zone (ISS-0075)."""
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=UTC)).isoformat()
