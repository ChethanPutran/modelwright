# app/api/routes/pipeline.py
"""Pipeline routes: execute pipelines, run controls, executions, templates and validation."""


import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from backend.api.models import (
    CreatePipelineJobRequest,
    ExecutePipelineRequest,
    ExecutionStatusResponse,
    JobCreationResponse,
    JobStatusResponse,
    ListJobsResponse,
    LogsResponse,
    StatisticsResponse,
    ValidationProblem,
    ValidationResponse,
)
from backend.api.run_logs import LogEntryPage, LogSearchResult, StepLogSummary
from backend.api.schemas.pipelines import (
    ARTIFACT_ENTRIES_EXAMPLE,
    ArtifactCategoryCounts,
    ArtifactEntry,
    ArtifactFilePreview,
    ArtifactOverview,
    LineageStrip,
    PipelineCode,
    PipelineDefinition,
    PipelineDefinitionSummary,
    PipelineDefinitionWrite,
    PipelineDocument,
)
from backend.controllers import dependents, lineage_strip
from backend.controllers.pipeline_controller import PipelineController, problem_text
from backend.core.engines.datasets.store import DatasetError, DatasetStore
from backend.core.features.bundles.service import graph_store
from backend.core.features.registry.store import RegistryStore
from backend.core.features.workspace import definitions
from backend.core.features.workspace.people import actor_of
from backend.core.features.workspace.pipeline_page import build_overview
from backend.core.features.workspace.runs import last_run
from backend.core.features.workspace.store import DefinitionNotFoundError, RevisionConflictError, get_workspace_store
from backend.core.pipeline.engine import artifact_views
from backend.core.pipeline.engine import templates as pipeline_templates
from backend.core.pipeline.engine.input_wiring import StepInput, explain_inputs
from backend.core.pipeline.engine.orchestrator import RunNotActiveError
from backend.core.pipeline.engine.run_store import LOG_LEVELS, RunStore
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project, require
from backend.core.tenancy.projects import project_of
from backend.dependencies.controller import get_pipeline_controller
from backend.dependencies.data import get_dataset_store
from backend.dependencies.ship import get_registry, get_run_store

logger = logging.getLogger(__name__)

async def _execution_in_project(http_request: HttpRequest) -> None:
    """Routes that name a run answer 404 for a run of another project (ISS-0045), as for an unknown one."""
    execution_id = http_request.path_params.get("execution_id")
    if not execution_id:
        return
    from backend.dependencies.controller import get_orchestrator

    project_id = await get_orchestrator().execution_project(execution_id)
    if project_id is not None and project_id != current_project(http_request):
        raise HTTPException(status_code=404, detail=f"Execution {execution_id} not found")


router = APIRouter(prefix="/pipelines", tags=["pipelines"], dependencies=[Depends(_execution_in_project)])


DEPLOYING_STAGES = ("deployment", "model_deployment")


def _require_deploy_role_for_deployments(pipeline_json: dict[str, Any] | None, http_request: HttpRequest) -> None:
    """A pipeline with a deployment step deploys: that needs the role the /deployment routes need (ISS-0001)."""
    nodes = (pipeline_json or {}).get("nodes") or []
    if any(isinstance(n, dict) and n.get("type") in DEPLOYING_STAGES for n in nodes):
        require(current_principal(http_request), "deploy")


async def _require_graphs_in_project(pipeline_json: dict[str, Any] | None, http_request: HttpRequest) -> None:
    """Steps may only use Model Studio graphs of the run's own project (ISS-0045)."""
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.core.engines.model_studio.store import GraphNotFoundError

    project_id = current_project(http_request)
    for node in (pipeline_json or {}).get("nodes") or []:
        config = node.get("config") if isinstance(node, dict) else None
        graph_id = config.get("model_graph") if isinstance(config, dict) else None
        if not isinstance(graph_id, str) or not graph_id.startswith("mg_"):
            continue
        try:
            graph_project = await get_model_studio_controller().graph_project(graph_id)
        except GraphNotFoundError:
            continue  # the step reports the unknown graph when it runs
        if graph_project != project_id:
            raise HTTPException(status_code=400, detail=f"Model graph '{graph_id}' is not in this project")


def _looks_like_path(key: str, value: str) -> bool:
    """A ``*_path`` setting, or any value written as a server path (absolute, ``~``, ``./`` or ``../``)."""
    return key.endswith("_path") or value.startswith(("/", "~", "./", "../")) or os.path.isabs(value)


def _literal_paths(pipeline_json: dict[str, Any] | None) -> list[str]:
    """Stage inputs given as paths, at any depth of a step's settings (``resume_from``, nested dataset settings, list
    entries), except ``@stage:`` references (ISS-0416)."""
    paths: list[str] = []

    def walk(key: str, value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(str(k), v)
        elif isinstance(value, list):
            for item in value:
                walk(key, item)
        elif isinstance(value, str):
            text = value.strip()
            if text and not text.startswith("@stage:") and _looks_like_path(key, text):
                paths.append(text)

    for node in (pipeline_json or {}).get("nodes") or []:
        config = node.get("config") if isinstance(node, dict) else None
        if isinstance(config, dict):
            walk("", config)
    return paths


async def _require_paths_in_project(pipeline_json: dict[str, Any] | None, http_request: HttpRequest) -> None:
    """Inputs given as paths may not read another project's uploaded dataset or run outputs (ISS-0046), nor the
    platform's own files (ISS-0416)."""
    from pathlib import Path

    from backend.api.routes.datasets import get_dataset_controller
    from backend.core.pipeline.engine.artifact_resolver import is_private_runtime_path
    from backend.core.platform.config import settings
    from backend.core.tenancy.projects import path_project
    from backend.dependencies.controller import get_orchestrator

    project_id = current_project(http_request)
    uploads = os.path.normpath(os.path.abspath(get_dataset_controller().store.root))
    for raw in _literal_paths(pipeline_json):
        # String normalisation only: this is a policy check and reads nothing; the step's own input checks
        # (artifact_resolver.check_input_path and check_input_project) resolve links before anything is read.
        path = os.path.normpath(os.path.abspath(os.path.expanduser(raw)))
        if settings.INPUT_PATH_CHECK and is_private_runtime_path(Path(path)):
            raise HTTPException(status_code=400, detail=f"{raw} is a platform file no step may read")
        owner = path_project(Path(path))
        if owner is not None and owner != project_id:
            raise HTTPException(status_code=400, detail=f"{raw} is in another project's output folder")
        if path.startswith(uploads + os.sep):
            dataset_id = path[len(uploads) + 1 :].split(os.sep, 1)[0]
            try:
                owner = project_of(get_dataset_controller().store.get(dataset_id))
            except DatasetError:
                owner = project_id  # not a stored dataset: the path check of the step decides
            if owner != project_id:
                raise HTTPException(status_code=400, detail=f"{raw} belongs to a dataset of another project")
        owners = await get_orchestrator().path_projects(path)
        if owners and project_id not in owners:
            raise HTTPException(status_code=400, detail=f"{raw} is an output of another project's run")


@router.post("/execute", response_model=ExecutionStatusResponse)
async def execute_pipeline(
    request: ExecutePipelineRequest,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> ExecutionStatusResponse:
    """
    Execute a pipeline from JSON definition
    
    This endpoint creates and executes a pipeline in one step.
    """
    pipeline_json = request.config.pipeline_json
    origin: dict[str, Any] = {}
    if request.pipeline_id:
        saved = await _definition_or_404(request.pipeline_id, http_request)
        origin["pipeline_revision"] = saved.get("revision")
        pipeline_json = pipeline_json or definitions.pipeline_json(saved["name"], saved["document"])
    _require_deploy_role_for_deployments(pipeline_json, http_request)
    try:
        await _require_graphs_in_project(pipeline_json, http_request)
        await _require_paths_in_project(pipeline_json, http_request)
    except HTTPException as exc:
        if exc.status_code == status.HTTP_400_BAD_REQUEST:  # the pipeline itself is wrong: keep the refused run, so Runs shows why
            await _record_refused_run(pipeline_json, str(exc.detail), http_request, request.pipeline_id, origin)
        raise
    try:
        result = await controller.execute_pipeline(
            user_id=request.user_id,
            priority=request.priority
        ) if not pipeline_json else await controller.execute_pipeline_definition(
            pipeline_json=pipeline_json,
            user_id=request.user_id,
            priority=request.priority,
            project_id=current_project(http_request),
            pipeline_id=request.pipeline_id,
            origin=origin,
        )
        response = ExecutionStatusResponse(**result)
        name = str((request.config.pipeline_json or {}).get("name") or "")
        if response.execution_id is not None:
            annotate(http_request, resource_id=str(response.execution_id), resource_label=name or None)
        return response
        
    except ValueError as e:
        await _record_refused_run(pipeline_json, str(e), http_request, request.pipeline_id, origin)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Failed to execute pipeline: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


async def _record_refused_run(
    pipeline_json: dict[str, Any] | None,
    reason: str,
    http_request: HttpRequest,
    pipeline_id: str | None,
    origin: dict[str, Any],
) -> None:
    """A run refused before it started, kept in the run history (``record_refused_run``)."""
    from backend.dependencies.controller import get_orchestrator

    if not pipeline_json:
        return
    await get_orchestrator().record_refused_run(
        pipeline_json, reason, current_project(http_request), pipeline_id, origin
    )


@router.post("/add", response_model=JobCreationResponse)
async def create_pipeline_job(
    request: CreatePipelineJobRequest,
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> JobCreationResponse:
    """
    Create a pipeline execution job
    
    Creates a job that can be executed later. If auto_execute is True,
    the job will be executed immediately.
    """
    _require_deploy_role_for_deployments(request.config.pipeline_json, http_request)
    try:
        # Create the job
        result = await controller.add_job(
            config=request.config,
            user_id="system",  # In real implementation, get from auth context
            tags=request.tags
        )
        
        # Auto-execute if requested
        if request.auto_execute and result.get("job_id"):
            job_id = result["job_id"]
            execution_result = await controller.execute_job(job_id)
            result["execution_id"] = execution_result.get("execution_id")
            result["execution_status"] = "started"
        
        return JobCreationResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Failed to create pipeline job: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/execute/{job_id}", response_model=ExecutionStatusResponse)
async def execute_pipeline_job(
    job_id: str,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> ExecutionStatusResponse:
    """
    Execute an existing pipeline job
    
    Starts the execution of a previously created pipeline job.
    """
    try:
        result = await controller.execute_job(job_id)
        
        if result.get("error"):
            raise HTTPException(status_code=404, detail=result["error"])
        
        return ExecutionStatusResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to execute pipeline job: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def get_pipeline_job_status(
    job_id: str,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> JobStatusResponse:
    """
    Get pipeline job status
    
    Returns detailed status information about a pipeline job.
    """
    status = await controller.get_job_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**status)


@router.get("/jobs", response_model=ListJobsResponse)
async def list_pipeline_jobs(
    status: str | None = Query(None, description="Filter by job status"),
    user_id: str | None = Query(None, description="Filter by user ID"),
    limit: int = Query(50, ge=1, le=100, description="Number of jobs to return"),
    offset: int = Query(0, ge=0, description="Number of jobs to skip"),
    controller: PipelineController = Depends(get_pipeline_controller)
) -> ListJobsResponse:
    """
    List all pipeline jobs with pagination and filters
    
    Returns a paginated list of pipeline jobs with total count.
    """
    result = await controller.list_jobs(
        status=status,
        user_id=user_id,
        limit=limit,
        offset=offset
    )
    return ListJobsResponse(**result)


@router.delete("/jobs/{job_id}", response_model=JobStatusResponse)
async def cancel_pipeline_job(
    job_id: str,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> JobStatusResponse:
    """
    Cancel a pipeline job
    
    Cancels a running or queued pipeline job.
    """
    cancelled = await controller.cancel_job(job_id)
    if cancelled:
        return JobStatusResponse(**cancelled)
    raise HTTPException(status_code=400, detail="Job cannot be cancelled or not found")


@router.get("/executions/{execution_id}/status", response_model=ExecutionStatusResponse)
async def get_execution_status(
    execution_id: str,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> ExecutionStatusResponse:
    """
    Get execution status directly
    
    Returns status information for a specific execution.
    """
    status = await controller.get_execution_status(execution_id)
    if "error" in status:
        raise HTTPException(status_code=404, detail=status["error"])
    return ExecutionStatusResponse(**status)


@router.get("/executions")
async def list_executions(
    http_request: HttpRequest,
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0, description="Runs to skip (newest first), to read the next page"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Recent pipeline executions of the current project, newest first (for the Execution Logs tab)."""
    executions = await controller.orchestrator.list_executions_with_history(
        limit=limit, project_id=current_project(http_request), offset=offset
    )
    return {"executions": executions}


@router.get("/executions/{execution_id}/logs", response_model=LogsResponse)
async def get_execution_logs(
    execution_id: UUID,
    node_id: str | None = Query(None, description="Filter logs by node ID"),
    tail: int = Query(100, ge=1, le=10000, description="Number of lines to return from the end"),
    controller: PipelineController = Depends(get_pipeline_controller)
) -> LogsResponse:
    """
    Get logs for an execution
    
    Returns execution logs, optionally filtered by node ID.
    """
    result = await controller.get_execution_logs(execution_id, node_id=node_id, tail=tail)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return LogsResponse(**result)


def _log_store(controller: PipelineController) -> RunStore:
    store = controller.orchestrator.run_store
    if store is None:
        raise HTTPException(status_code=503, detail="Run history is not available (the run store did not start)")
    return store


def _levels(levels: str | None) -> list[str] | None:
    """'warning,error' -> ['warning', 'error']; unknown names are a 422."""
    if not levels:
        return None
    chosen = [part.strip().lower() for part in levels.split(",") if part.strip()]
    unknown = sorted(set(chosen) - set(LOG_LEVELS))
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown log level(s): {', '.join(unknown)}")
    return chosen


@router.get("/executions/{execution_id}/log-entries", response_model=LogEntryPage)
async def get_log_entries(
    execution_id: UUID,
    node_id: str | None = Query(None, description="Only this step"),
    levels: str | None = Query(None, description="Comma list of debug, info, warning, error; default all"),
    around: int | None = Query(None, description="Centre the page on this line (jump to a search match)"),
    limit: int = Query(200, ge=1, le=2000),
    cursor: str | None = Query(None, description="next_cursor or prev_cursor of a previous page"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> LogEntryPage:
    """Structured log lines of a run, oldest first, filtered by step and level and paged by line number."""
    after = before = None
    if cursor:
        if cursor[:1] not in ("a", "b") or not cursor[1:].isdigit():
            raise HTTPException(status_code=422, detail="Invalid cursor")
        after, before = (int(cursor[1:]), None) if cursor[0] == "a" else (None, int(cursor[1:]))
    page = await _log_store(controller).log_entries(
        str(execution_id), node_id, _levels(levels), after=after, before=before, around=around, limit=limit
    )
    items = page["items"]
    return LogEntryPage(
        items=items,
        total=page["total"],
        next_cursor=f"a{items[-1]['line']}" if items and page["has_more_after"] else None,
        prev_cursor=f"b{items[0]['line']}" if items and page["has_more_before"] else None,
    )


@router.get("/executions/{execution_id}/log-search", response_model=LogSearchResult)
async def search_logs(
    execution_id: UUID,
    q: str = Query(..., min_length=2, max_length=200, description="Text to find (case-insensitive)"),
    node_id: str | None = Query(None),
    levels: str | None = Query(None),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> LogSearchResult:
    """Line numbers whose message contains ``q``, for '3 of 12' match navigation (at most 1000)."""
    lines, truncated = await _log_store(controller).log_search(str(execution_id), q, node_id, _levels(levels))
    return LogSearchResult(q=q, lines=lines, truncated=truncated)


@router.get("/executions/{execution_id}/log-summary", response_model=list[StepLogSummary])
async def get_log_summary(
    execution_id: UUID, controller: PipelineController = Depends(get_pipeline_controller)
) -> list[StepLogSummary]:
    """Per step: line, warning and error counts (step badges and the footer of the Logs screen)."""
    return [StepLogSummary(**row) for row in await _log_store(controller).log_summary(str(execution_id))]


@router.get("/executions/{execution_id}/logs/download")
async def download_logs(
    execution_id: UUID,
    node_id: str | None = Query(None, description="Only this step"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> PlainTextResponse:
    """The run's log as a text file, one ``<time> - [level] [node] message`` line each."""
    lines = await _log_store(controller).logs(str(execution_id), node_id)
    name = f"run-{str(execution_id)[:8]}" + (f"-{node_id}" if node_id else "") + ".log"
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return PlainTextResponse(
        "\n".join(lines) + ("\n" if lines else ""), headers={"Content-Disposition": f'attachment; filename="{safe}"'}
    )


@router.get("/executions/{execution_id}/metrics")
async def get_execution_metrics(
    execution_id: UUID,
    node_id: str | None = Query(None, description="Only this step"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Stored chart points of a run: ``{node_id: {metric: [[step, value], ...]}}`` (ISS-0004)."""
    return {
        "execution_id": str(execution_id),
        "metrics": await controller.orchestrator.get_execution_metrics(execution_id, node_id),
    }


@router.get("/artifacts")
async def list_run_artifacts(
    http_request: HttpRequest,
    kind: str | None = Query(
        None, description="model_path | output_path | report_path | endpoint | checkpoint | model_graph"
    ),
    limit: int = Query(100, ge=1, le=1000),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Outputs of the current project's stored runs with the step that produced them, newest first (ISS-0004)."""
    artifacts = await controller.orchestrator.list_artifacts(kind, limit, current_project(http_request))
    return {"artifacts": [_with_stage_kinds(a) for a in artifacts]}


def _with_stage_kinds(artifact: dict[str, Any]) -> dict[str, Any]:
    """Adds what a stage's artifact field needs to offer the output: ``stage_kinds`` (the field ``accept`` kinds it
    satisfies, from the resolver's aliases) and ``produced`` (False when the step only passes the file through, as a
    deployment or batch job does with its model), and for a local model folder ``model_kind``, which tells the form
    the settings that apply."""
    from backend.core.pipeline.engine.artifact_resolver import KIND_ALIASES, NODE_OUTPUTS

    category = str(artifact.get("category") or "")
    kinds = sorted({category, *(k for k, generic in KIND_ALIASES.items() if generic == category)})
    outputs = NODE_OUTPUTS.get(str(artifact.get("step_type") or ""))
    produced = outputs is None or artifact.get("kind") in outputs.values()
    found = {**artifact, "stage_kinds": kinds, "produced": produced}
    uri = str(artifact.get("uri") or "")
    if category == "model" and "://" not in uri and os.path.isdir(uri):
        from backend.core.engines.ml.inference.batch import model_kind

        found["model_kind"] = model_kind(uri)
    return found


async def _local_artifact(uri: str, http_request: HttpRequest, controller: PipelineController) -> str:
    """The stored path of a local output of the current project's runs; 404 for anything else."""
    stored = await controller.orchestrator.artifact_uri(uri, current_project(http_request))
    if stored is None or "://" in stored:
        raise HTTPException(status_code=404, detail="No local artifact with that path in this project")
    from backend.core.pipeline.engine.artifact_resolver import allowed_input_roots

    # Outputs are written under the runtime folder (ISS-0043); never serve a stored path that resolves elsewhere.
    real = os.path.realpath(stored)
    for root in allowed_input_roots():
        if real.startswith(str(root).rstrip(os.sep) + os.sep):
            return real
    raise HTTPException(status_code=404, detail="No local artifact with that path in this project")


@router.get("/artifacts/details")
async def get_artifact_details(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Size, files and the first records of an output of the current project's runs."""
    from backend.core.pipeline.engine.artifact_files import describe

    stored = await _local_artifact(uri, http_request, controller)
    return {"uri": stored, **await asyncio.to_thread(describe, stored)}


@router.get("/artifacts/download")
async def download_artifact(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> FileResponse:
    """An output of the current project's runs: the file itself, or a folder as a zip."""
    from backend.core.pipeline.engine.artifact_files import ArtifactTooLarge, zip_artifact

    stored = await _local_artifact(uri, http_request, controller)
    path = Path(stored)
    if path.is_file():
        return FileResponse(path, filename=path.name)
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="The artifact's files are no longer on the server")
    try:
        archive = await asyncio.to_thread(zip_artifact, stored)
    except ArtifactTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    return FileResponse(
        archive, filename=f"{path.name}.zip", media_type="application/zip",
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )


@router.get("/artifacts/summary", response_model=ArtifactCategoryCounts)
async def get_artifact_summary(
    http_request: HttpRequest, run_store: RunStore = Depends(get_run_store)
) -> dict[str, Any]:
    """Counts of the current project's artifacts per category, for the Artifacts screen's group list."""
    from backend.core.tenancy.identity.store import get_identity_store

    project_id = current_project(http_request)
    project = await get_identity_store().project(project_id)
    return await artifact_views.summary(run_store, project_id, str((project or {}).get("name") or ""))


@router.get(
    "/artifacts/entries",
    response_model=list[ArtifactEntry],
    responses={200: {"content": {"application/json": {"example": ARTIFACT_ENTRIES_EXAMPLE}}}},
)
async def list_artifact_entries(
    http_request: HttpRequest,
    category: Literal[
        "dataset", "tokenizer", "model", "checkpoint", "predictions", "report", "model_graph", "endpoint"
    ] = Query(...),
    q: str | None = Query(None, max_length=200, description="Matches path, step or run"),
    run_store: RunStore = Depends(get_run_store),
) -> list[dict[str, Any]]:
    """One category's artifacts of the current project, newest first."""
    return await artifact_views.entries(run_store, current_project(http_request), category, q)


@router.get("/artifacts/overview", response_model=ArtifactOverview)
async def get_artifact_overview(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096),
    run_store: RunStore = Depends(get_run_store),
) -> dict[str, Any]:
    """One artifact: kind, producing step, storage, what uses it, what it was made from and its top-level files."""
    try:
        return await artifact_views.overview(run_store, current_project(http_request), uri)
    except artifact_views.ArtifactNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/artifacts/preview", response_model=ArtifactFilePreview)
async def get_artifact_preview(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096),
    file: str = Query("", max_length=4096, description="Path relative to the artifact"),
    run_store: RunStore = Depends(get_run_store),
) -> dict[str, Any]:
    """The start of one text or JSON file of an artifact."""
    try:
        return await artifact_views.preview(run_store, current_project(http_request), uri, file)
    except artifact_views.ArtifactNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/lineage")
async def get_lineage(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096, description="An artifact path, endpoint or graph:<id>"),
    direction: Literal["both", "up", "down"] = Query("both"),
    depth: int = Query(20, ge=1, le=20),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Lineage of an artifact in the current project: the steps and inputs that made it, and what was made from it."""
    return await controller.orchestrator.lineage(uri, current_project(http_request), direction, depth)


@router.get("/lineage/strip", response_model=LineageStrip)
async def get_lineage_strip(
    http_request: HttpRequest,
    uri: str | None = Query(None, min_length=1, max_length=4096, description="A dataset's or model's path"),
    execution_id: str | None = Query(None, min_length=1, max_length=64, description="A run"),
    deployment_id: str | None = Query(None, min_length=1, max_length=64, description="A deployment"),
    run_store: RunStore = Depends(get_run_store),
    registry: RegistryStore = Depends(get_registry),
    datasets: DatasetStore = Depends(get_dataset_store),
) -> LineageStrip:
    """The data, model graph, runs, models and deployments connected to one object of the current project, in that
    order, each with the name and id of its page. Name exactly one object."""
    if sum(value is not None for value in (uri, execution_id, deployment_id)) != 1:
        raise HTTPException(status_code=422, detail="Name exactly one of uri, execution_id and deployment_id")
    try:
        return await lineage_strip.lineage_strip(
            current_project(http_request), run_store, registry, datasets, graph_store(),
            uri=uri, execution_id=execution_id, deployment_id=deployment_id,
        )
    except lineage_strip.StripTargetNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/lineage/impact")
async def get_lineage_impact(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096, description="An artifact path, e.g. a dataset"),
    depth: int = Query(20, ge=1, le=20),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """What was made from an artifact in the current project, each with a status: ``current``, ``stale`` (an input
    changed since it was made, or one of its inputs is stale) or ``unknown`` (an input was not hashed). Hashes the
    local files of the artifact's inputs now, so a large dataset takes a moment."""
    return await controller.orchestrator.impact(uri, current_project(http_request), depth)


@router.get("/lineage/status")
async def get_artifact_status(
    http_request: HttpRequest,
    uri: str = Query(..., min_length=1, max_length=4096, description="An artifact path, e.g. a model"),
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Whether an artifact still matches what it was made from: ``current``, ``stale`` (an input changed, in a way
    that still works), ``invalid`` (an input changed in a breaking way: a removed column, a changed vocabulary) or
    ``unknown``; ``changes`` names each changed input and why. Only inputs a run of the project recorded are hashed."""
    return await controller.orchestrator.artifact_status(uri, current_project(http_request))


@router.get("/statistics", response_model=StatisticsResponse)
async def get_pipeline_statistics(
    user_id: str | None = Query(None, description="Filter by user ID"),
    controller: PipelineController = Depends(get_pipeline_controller)
) -> StatisticsResponse:
    """
    Get pipeline statistics
    
    Returns aggregated statistics about pipeline jobs.
    """
    try:
        stats = await controller.get_statistics(user_id=user_id)
        return StatisticsResponse(**stats)
    except Exception as e:
        logger.error(f"Failed to get pipeline statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/templates", response_model=pipeline_templates.TemplateGallery)
async def get_pipeline_templates() -> pipeline_templates.TemplateGallery:
    """The pipeline template gallery: templates with their steps and the inputs they need, and modality filters."""
    return pipeline_templates.gallery()


@router.get("/templates/{template_id}", response_model=pipeline_templates.PipelineTemplate)
async def get_pipeline_template(template_id: str) -> pipeline_templates.PipelineTemplate:
    """One pipeline template."""
    try:
        return pipeline_templates.get_template(template_id)
    except pipeline_templates.TemplateNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post("/templates/{template_id}/instantiate", response_model=pipeline_templates.InstantiatedTemplate)
async def instantiate_template(template_id: str) -> pipeline_templates.InstantiatedTemplate:
    """Stages for the pipeline canvas, built from a template with the stage catalog's defaults."""
    try:
        return pipeline_templates.instantiate(template_id)
    except pipeline_templates.TemplateNotFound as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@router.post("/inputs", response_model=dict[str, list[StepInput]])
async def explain_pipeline_inputs(document: PipelineDocument) -> dict[str, list[StepInput]]:
    """What each step takes as input and which step supplies it, resolved the way a run does (the canvas draws an
    arrow from every supplier and the inspector lists them)."""
    return explain_inputs(
        [n.model_dump(by_alias=True) for n in document.nodes], [e.model_dump() for e in document.edges]
    )


@router.post("/validate", response_model=ValidationResponse)
async def validate_pipeline(
    pipeline_json: dict[str, Any],
    http_request: HttpRequest,
    controller: PipelineController = Depends(get_pipeline_controller)
) -> ValidationResponse:
    """
    Validate a pipeline definition

    Everything ``POST /execute`` would refuse the run for, without starting it: the project, path and role checks of
    the run, then every step's settings (all of them, not only the first that fails) and the graph. The body is the
    ``pipeline_json`` that ``/execute`` takes; ``{"name", "document"}`` for a saved pipeline's document as edited on
    the canvas (settings under ``settings``); or ``{"pipeline_id": ...}`` for the latest revision of a saved pipeline.
    """
    if isinstance(pipeline_json.get("document"), dict) and not pipeline_json.get("nodes"):
        pipeline_json = definitions.pipeline_json(str(pipeline_json.get("name") or "Pipeline"), pipeline_json["document"])
    elif pipeline_json.get("pipeline_id") and not pipeline_json.get("nodes"):
        saved = await _definition_or_404(str(pipeline_json["pipeline_id"]), http_request)
        pipeline_json = definitions.pipeline_json(saved["name"], saved["document"])
    problems: list[dict[str, Any]] = []
    try:
        _require_deploy_role_for_deployments(pipeline_json, http_request)
        await _require_graphs_in_project(pipeline_json, http_request)
        await _require_paths_in_project(pipeline_json, http_request)
    except HTTPException as exc:
        if exc.status_code not in (status.HTTP_400_BAD_REQUEST, status.HTTP_403_FORBIDDEN):
            raise
        problems.append({"step_id": None, "step": None, "field": None, "message": str(exc.detail)})
    try:
        result = await controller.validate_pipeline(pipeline_json, current_project(http_request))
    except (KeyError, TypeError) as exc:  # a document too malformed to read (a node without an id)
        logger.info("Pipeline definition is unreadable: %s", exc, exc_info=True)
        result = {"problems": [{"step_id": None, "step": None, "field": None, "message": f"Unreadable pipeline: {exc}"}]}
    problems.extend(result["problems"])
    valid = not problems
    return ValidationResponse(
        valid=valid,
        message="Pipeline definition is valid" if valid else "Pipeline definition is invalid",
        user_id=None,
        status="success" if valid else "error",
        errors=[problem_text(p) for p in problems] or None,
        problems=[ValidationProblem(**p) for p in problems],
        tags=[],
        nodes=len(pipeline_json.get("nodes") or []),
        edges=len(pipeline_json.get("edges") or []),
    )


# ---------------------------------------------------------------- controls

def _control_error(exc: Exception) -> HTTPException:
    if isinstance(exc, RunNotActiveError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc).strip("'\""))
    return HTTPException(status_code=400, detail=str(exc))


@router.post("/executions/{execution_id}/{action}")
async def control_execution(
    execution_id: UUID,
    action: Literal["pause", "resume", "stop"],
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Pause, resume or stop a whole pipeline run."""
    try:
        return await controller.orchestrator.control_execution(execution_id, action)
    except (KeyError, ValueError) as exc:
        raise _control_error(exc) from exc


@router.post("/executions/{execution_id}/nodes/{node_id}/{action}")
async def control_execution_node(
    execution_id: UUID,
    node_id: str,
    action: Literal["pause", "resume", "stop"],
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Pause, resume or stop one step of a pipeline run."""
    try:
        return await controller.orchestrator.control_node(execution_id, node_id, action)
    except (KeyError, ValueError) as exc:
        raise _control_error(exc) from exc


class NodeSettingsUpdate(BaseModel):
    settings: dict[str, Any] = Field(..., description="Settings to change, e.g. {\"limit\": 200}")


@router.patch("/executions/{execution_id}/nodes/{node_id}/settings")
async def update_execution_node_settings(
    execution_id: UUID,
    node_id: str,
    body: NodeSettingsUpdate,
    controller: PipelineController = Depends(get_pipeline_controller),
) -> dict[str, Any]:
    """Change the settings of a step that hasn't started yet."""
    try:
        return await controller.orchestrator.update_node_settings(execution_id, node_id, body.settings)
    except (KeyError, ValueError) as exc:
        raise _control_error(exc) from exc
    except Exception as exc:  # pydantic validation of the new settings
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/stages")
async def get_stage_catalog() -> dict[str, Any]:
    """Stages the builder can add, with their settings forms and options, and the palette that lists them."""
    from backend.core.pipeline.engine.stage_catalog import repeat_fields, stage_catalog, stage_palette

    return {"stages": stage_catalog(), "palette": stage_palette(), "repeat": repeat_fields()}


# --- saved pipelines (d21 Workspace) -----------------------------------------------------------------------------------

# Runs scanned for the latest run of each saved pipeline (newest first).
DEFINITION_RUN_SCAN = 200


async def _definition_or_404(pipeline_id: str, http_request: HttpRequest) -> dict[str, Any]:
    try:
        return await get_workspace_store().get_definition(current_project(http_request), pipeline_id)
    except DefinitionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


async def _runs_by_definition(project_id: str) -> dict[str, dict[str, Any]]:
    """The newest run of each saved pipeline of the project."""
    from backend.dependencies.controller import get_orchestrator

    newest: dict[str, dict[str, Any]] = {}
    for run in await get_orchestrator().list_executions_with_history(limit=DEFINITION_RUN_SCAN, project_id=project_id):
        pipeline_id = run.get("pipeline_id")
        if isinstance(pipeline_id, str) and pipeline_id not in newest:
            newest[pipeline_id] = run
    return newest


async def _definition_view(saved: dict[str, Any], run: dict[str, Any] | None) -> PipelineDefinition:
    from backend.dependencies.controller import get_orchestrator

    latest = None
    if run is not None and run.get("started_at"):
        store = get_orchestrator().run_store
        node_id = definitions.running_step(run)
        tail = await store.logs(str(run["execution_id"]), node_id) if store is not None and node_id else []
        latest = definitions.run_state(run, tail)
    return PipelineDefinition.model_validate(
        {
            **{k: saved[k] for k in ("id", "project_id", "name", "revision", "document", "updated_at", "updated_by")},
            "latest_execution_id": str(run["execution_id"]) if run else None,
            "latest_run": latest,
        }
    )


async def _checked_document(body: PipelineDefinitionWrite, http_request: HttpRequest) -> tuple[str, dict[str, Any]]:
    """The name and document to store: stage types known, graphs and input paths of this project (as for a run)."""
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="A saved pipeline needs a name")
    document = body.document.model_dump(mode="json", by_alias=True)
    try:
        definitions.check_document(document, definitions.stage_ids())
    except definitions.DefinitionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    runnable = definitions.pipeline_json(name, document)
    await _require_graphs_in_project(runnable, http_request)
    await _require_paths_in_project(runnable, http_request)
    return name, await _training_settings_in_recipes(name, document, current_project(http_request))


async def _training_settings_in_recipes(name: str, document: dict[str, Any], project_id: str) -> dict[str, Any]:
    """The document with the hyperparameters of Training steps that name no recipe moved into new recipes."""
    from backend.controllers.recipe_controller import get_recipe_controller
    from backend.core.features.training import recipes, step_recipe

    store = get_recipe_controller().store

    def create(recipe_name: str, settings: dict[str, Any]) -> dict[str, Any]:
        return store.create(recipe_name, settings, dict.fromkeys(recipes.BINDING_FIELDS), project_id)

    moved, _ = await asyncio.to_thread(step_recipe.move_to_recipes, document, name, create)
    return moved


@router.get("/definitions", response_model=list[PipelineDefinitionSummary])
async def list_definitions(http_request: HttpRequest) -> list[PipelineDefinitionSummary]:
    """Saved pipelines of the current project, most recently edited first, each with its newest run."""
    project_id = current_project(http_request)
    saved = await get_workspace_store().list_definitions(project_id)
    runs = await _runs_by_definition(project_id) if saved else {}
    return [
        PipelineDefinitionSummary.model_validate(
            {
                **{k: d[k] for k in ("id", "name", "revision", "updated_at", "updated_by")},
                "nodes": len(d["document"].get("nodes") or []),
                "last_run": last_run(runs[d["id"]]) if d["id"] in runs else None,
            }
        )
        for d in saved
    ]


@router.get("/definitions/{pipeline_id}/overview")
async def definition_overview(pipeline_id: str, http_request: HttpRequest) -> dict[str, Any]:
    """Everything that belongs to one saved pipeline: revisions, recipes, runs, sweeps, automations and the artifacts of
    its newest run (D22 §7.2)."""
    from backend.controllers.recipe_controller import get_recipe_controller
    from backend.core.features.automations.store import get_automation_store
    from backend.core.features.sweeps.store import get_sweep_store
    from backend.dependencies.controller import get_orchestrator

    project_id = current_project(http_request)
    store = get_workspace_store()
    try:
        saved = await store.get_definition(project_id, pipeline_id)
    except DefinitionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    revisions = await store.list_revisions(project_id, pipeline_id)
    runs = await get_orchestrator().list_executions_with_history(limit=DEFINITION_RUN_SCAN, project_id=project_id)
    recipes = await get_recipe_controller().list_recipes(project_id)
    sweeps = await get_sweep_store().for_project(project_id)
    automations = await get_automation_store().list_automations(project_id)
    return build_overview(saved, revisions, runs, recipes, sweeps, automations)


@router.post("/definitions", response_model=PipelineDefinition, status_code=201)
async def create_definition(body: PipelineDefinitionWrite, http_request: HttpRequest) -> PipelineDefinition:
    name, document = await _checked_document(body, http_request)
    saved = await get_workspace_store().create_definition(
        current_project(http_request), name, document, actor_of(current_principal(http_request))
    )
    logger.info("Saved pipeline %s (%s) created in project %s", saved["id"], name, saved["project_id"])
    return await _definition_view(saved, None)


@router.get("/definitions/{pipeline_id}", response_model=PipelineDefinition)
async def get_definition(pipeline_id: str, http_request: HttpRequest) -> PipelineDefinition:
    saved = await _definition_or_404(pipeline_id, http_request)
    runs = await _runs_by_definition(saved["project_id"])
    return await _definition_view(saved, runs.get(pipeline_id))


@router.put("/definitions/{pipeline_id}", response_model=PipelineDefinition)
async def update_definition(
    pipeline_id: str, body: PipelineDefinitionWrite, http_request: HttpRequest
) -> PipelineDefinition:
    """Save the canvas; 409 when it was saved from an older revision than the stored one."""
    if body.base_revision is None:
        raise HTTPException(status_code=400, detail="base_revision is required: send the revision you edited")
    await _definition_or_404(pipeline_id, http_request)
    name, document = await _checked_document(body, http_request)
    try:
        saved = await get_workspace_store().update_definition(
            current_project(http_request),
            pipeline_id,
            name,
            document,
            body.base_revision,
            actor_of(current_principal(http_request)),
        )
    except DefinitionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RevisionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    runs = await _runs_by_definition(saved["project_id"])
    return await _definition_view(saved, runs.get(pipeline_id))


@router.delete("/definitions/{pipeline_id}", status_code=204)
async def delete_definition(
    pipeline_id: str,
    http_request: HttpRequest,
    force: bool = Query(False, description="delete although something uses it (the users are then left pointing at nothing)"),
) -> None:
    """Delete a saved pipeline; its runs are kept. Refused with 409 while an automation runs it, unless ``force`` is set."""
    users = await dependents.users_of_pipeline(current_project(http_request), pipeline_id)
    if users and not force:
        raise HTTPException(status_code=409, detail=dependents.refusal("pipeline", users))
    try:
        await get_workspace_store().delete_definition(current_project(http_request), pipeline_id)
    except DefinitionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    logger.info("Saved pipeline %s deleted", pipeline_id)


@router.get("/definitions/{pipeline_id}/code", response_model=PipelineCode)
async def get_definition_code(
    pipeline_id: str,
    http_request: HttpRequest,
    code_format: Literal["yaml", "python"] = Query("yaml", alias="format"),
) -> PipelineCode:
    saved = await _definition_or_404(pipeline_id, http_request)
    try:
        return PipelineCode(format=code_format, text=definitions.code(saved["name"], saved["document"], code_format))
    except definitions.CodeFormatUnavailableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
