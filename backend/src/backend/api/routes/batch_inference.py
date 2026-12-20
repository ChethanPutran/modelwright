"""Batch inference jobs: run a stored model over a dataset (``/batch-inference``)."""

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.api.models import (
    ExecutionStatusResponse,
    JobCreationResponse,
    JobStatusResponse,
)
from backend.api.schemas.base import Page
from backend.api.schemas.batch_inference import (
    BATCH_JOBS_EXAMPLE,
    BATCH_PREDICTIONS_EXAMPLE,
    BatchInferenceSummary,
    BatchJobListItem,
    BatchPrediction,
    RenameBatchJobRequest,
)
from backend.controllers.batch_inference_controller import BatchInferenceController
from backend.core.engines.ml.inference.config import BatchInferenceConfig
from backend.core.features.inference.jobs import (
    BatchJobActiveError,
    BatchJobNameError,
    BatchJobNotFoundError,
    BatchJobs,
)
from backend.core.pipeline.engine.control import controls, step_scope
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.controller import get_orchestrator
from backend.dependencies.ship import get_batch_jobs, page_offset

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/batch-inference", tags=["batch-inference"])


def get_batch_inference_controller(
    orchestrator: Any = Depends(get_orchestrator),
) -> BatchInferenceController:
    return BatchInferenceController(orchestrator)


class StartBatchInferenceRequest(BaseModel):
    config: BatchInferenceConfig = Field(default_factory=BatchInferenceConfig)
    auto_execute: bool = False
    tags: list[str] = Field(default_factory=list)


@router.post("/add", response_model=JobCreationResponse)
async def create_batch_inference_job(
    request: StartBatchInferenceRequest,
    http_request: Request,
    controller: BatchInferenceController = Depends(get_batch_inference_controller),
) -> JobCreationResponse:
    principal = current_principal(http_request)
    try:
        result = await controller.add_job(
            config=request.config,
            tags=request.tags,
            user_id=principal.user_id or principal.subject,
            auto_execute=request.auto_execute,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return JobCreationResponse(**result)


@router.post("/execute/{job_id}", response_model=ExecutionStatusResponse)
async def execute_batch_inference_job(
    job_id: str,
    controller: BatchInferenceController = Depends(get_batch_inference_controller),
) -> ExecutionStatusResponse:
    result = await controller.execute_job(job_id)
    if result.get("error"):
        raise HTTPException(status_code=404, detail=result["error"])
    return ExecutionStatusResponse(**result)


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def get_batch_inference_status(
    job_id: str,
    controller: BatchInferenceController = Depends(get_batch_inference_controller),
) -> JobStatusResponse:
    status = await controller.get_job_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**status)


# ---------------------------------------------------------------- jobs list, summary, predictions (d21 BatchInference)

MAX_PREDICTIONS_PAGE = 500


def _live_jobs(orchestrator: Any) -> dict[str, dict[str, Any]]:
    """This process's batch jobs: their pause state and last progress metrics (rows written, rows to do)."""
    live = {}
    for job in orchestrator.list_jobs(job_type="batch_inference", limit=1000)["jobs"]:
        status = (job.metadata or {}).get("stage_status") or {}
        try:
            control = controls.node_state(*step_scope(job.execution_id, job.node_id, job.job_id))
        except (KeyError, TypeError, ValueError):
            control = None
        live[str(job.job_id)] = {"control": control, "metrics": status.get("metrics") or {}}
    return live


@router.get(
    "/jobs",
    response_model=Page[BatchJobListItem],
    responses={200: {"content": {"application/json": {"example": BATCH_JOBS_EXAMPLE}}}},
)
async def list_batch_jobs(
    http_request: Request,
    limit: int = Query(50, ge=1, le=500),
    cursor: str | None = Query(None),
    jobs: BatchJobs = Depends(get_batch_jobs),
    orchestrator: Any = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Batch inference jobs of the project, newest first."""
    items, following = await jobs.list_jobs(
        current_project(http_request), page_offset(cursor), limit, _live_jobs(orchestrator)
    )
    return {"items": items, "next_cursor": str(following) if following is not None else None}


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_batch_job(
    job_id: str,
    http_request: Request,
    jobs: BatchJobs = Depends(get_batch_jobs),
    orchestrator: Any = Depends(get_orchestrator),
) -> None:
    """Remove a finished batch job from the list (its run stays in Pipeline Runs); a running job answers 409."""
    try:
        await jobs.delete(current_project(http_request), job_id, _live_jobs(orchestrator).get(job_id))
    except BatchJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except BatchJobActiveError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch("/jobs/{job_id}", response_model=BatchJobListItem)
async def rename_batch_job(
    job_id: str,
    body: RenameBatchJobRequest,
    http_request: Request,
    jobs: BatchJobs = Depends(get_batch_jobs),
    orchestrator: Any = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Name a batch job (any status); the Batch screen then shows the name instead of ``batch-<id>``."""
    project_id = current_project(http_request)
    try:
        name = await jobs.rename(project_id, job_id, body.name)
    except BatchJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except BatchJobNameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    annotate(http_request, resource_id=job_id, resource_label=name, summary="batch job renamed")
    return await jobs.item(project_id, job_id, _live_jobs(orchestrator).get(job_id))


@router.get("/jobs/{job_id}/summary", response_model=BatchInferenceSummary)
async def get_batch_summary(
    job_id: str,
    http_request: Request,
    jobs: BatchJobs = Depends(get_batch_jobs),
    orchestrator: Any = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Live summary of a batch job: counts, throughput, ETA, class histogram and low-confidence rows."""
    try:
        return await jobs.summary(current_project(http_request), job_id, _live_jobs(orchestrator).get(job_id))
    except BatchJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/jobs/{job_id}/predictions",
    response_model=Page[BatchPrediction],
    responses={200: {"content": {"application/json": {"example": BATCH_PREDICTIONS_EXAMPLE}}}},
)
async def get_batch_predictions(
    job_id: str,
    http_request: Request,
    limit: int = Query(20, ge=1, le=MAX_PREDICTIONS_PAGE),
    cursor: str | None = Query(None, description="Opaque line offset"),
    max_confidence: float | None = Query(None, ge=0, le=1, description="Only rows below this confidence"),
    jobs: BatchJobs = Depends(get_batch_jobs),
) -> dict[str, Any]:
    """Rows of predictions.jsonl (works while the job runs)."""
    try:
        items, following = await jobs.predictions(
            current_project(http_request), job_id, page_offset(cursor), limit, max_confidence
        )
    except BatchJobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"items": items, "next_cursor": str(following) if following is not None else None}
