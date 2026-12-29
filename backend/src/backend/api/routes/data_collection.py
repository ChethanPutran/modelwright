# app/api/routes/data_collection.py
"""Data collection routes: create, run and inspect scraping jobs."""

import logging
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.api.models import (
    ExecutionStatusResponse,
    JobCreationResponse,
    JobStatusResponse,
    ListJobsResponse,
    ListResourcesResponse,
    StartCollectionRequest,
    StatisticsResponse,
)
from backend.controllers.data_collection_controller import DataCollectionController
from backend.dependencies.controller import get_data_collection_controller

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/data-collection", tags=["data-collection"])


@router.post("/add", response_model=JobCreationResponse)
async def create_collection_job(
    request: StartCollectionRequest,
    user_id: str | None = Query(None, description="User ID for job ownership (optional)"),
    controller: DataCollectionController = Depends(get_data_collection_controller),
) -> JobCreationResponse:
    """
    Create a data collection job
    
    Creates a job that can be executed later. If auto_execute is True,
    the job will be executed immediately.
    """
    try:
        # Create the job
        result = await controller.add_job(config=request.config, user_id=user_id,
                                          auto_execute=request.auto_execute)
        return JobCreationResponse(**result)
        
    except Exception as e:
        logger.error(f"Failed to create data collection job: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/execute/{job_id}", response_model=ExecutionStatusResponse)
async def execute_collection_job(
    job_id: str,
    controller: DataCollectionController = Depends(get_data_collection_controller)
) -> ExecutionStatusResponse:
    """
    Execute an existing data collection job
    
    Starts the execution of a previously created job.
    """

    try:
        result = await controller.execute_job(job_id)

        # Controller now always returns {"status": ...}
        if result.get("status") == "error" or result.get("error"):
            raise HTTPException(
                status_code=400,
                detail=result.get("error", "Failed to execute job"),
            )

        return ExecutionStatusResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to execute data collection job: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def get_job_status(
    job_id: str,
    controller: DataCollectionController = Depends(get_data_collection_controller)
) -> JobStatusResponse:
    """Get collection job status with details"""
    status = await controller.get_job_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**status)


@router.post("/remove/{job_id}", response_model=JobStatusResponse)
async def remove_collection_job(
    job_id: str,
    controller: DataCollectionController = Depends(get_data_collection_controller)
) -> JobStatusResponse:
    """Remove a running data collection job"""
    removed = await controller.remove_job(job_id)
    if removed:
        return JobStatusResponse(**removed)
    else:
        raise HTTPException(status_code=400, detail="Job cannot be removed or not found")


@router.get("/sources", response_model=ListResourcesResponse)
async def get_available_sources() -> ListResourcesResponse:
    """Scrapers that can run together in one data collection job."""
    from backend.core.engines.data_collection.sources import SCRAPER_CLASSES

    return ListResourcesResponse(
        items=[
            {"name": name, "kind": cls.kind, "label": cls.name, "description": cls.description}
            for name, cls in SCRAPER_CLASSES.items()
        ],
        user_id=None,
        status="success",
        message="Available data sources retrieved successfully",
        error=None,
        tags=[]
    )


@router.get("/progress/{job_id}")
async def get_collection_progress(
    job_id: str,
    controller: DataCollectionController = Depends(get_data_collection_controller),
) -> dict[str, Any]:
    """Latest live status of every scraper in a collection job."""
    try:
        job = controller._get_job(UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid job ID") from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "status": getattr(job.status, "value", job.status),
        "progress": job.progress,
        "collection": job.metadata.get("collection_status"),
    }


@router.get("/jobs", response_model=ListJobsResponse)
async def list_collection_jobs(
    status: str | None = Query(None, description="Filter by job status"),
    user_id: str | None = Query(None, description="Filter by user ID"),
    limit: int = Query(50, ge=1, le=100, description="Number of jobs to return"),
    offset: int = Query(0, ge=0, description="Number of jobs to skip"),
    controller: DataCollectionController = Depends(get_data_collection_controller)
) -> ListJobsResponse:
    """
    List all data collection jobs with pagination and filters
    
    Returns a paginated list of jobs with total count.
    """
    result = await controller.list_jobs(
        status=status,
        limit=limit,
        offset=offset,
        job_type="data_collection",
        user_id=user_id
    )
    return ListJobsResponse(**result)


@router.get("/statistics", response_model=StatisticsResponse)
async def get_collection_statistics(
    user_id: str | None = Query(None, description="Filter by user ID"),
    controller: DataCollectionController = Depends(get_data_collection_controller)
) -> StatisticsResponse:
    """
    Get statistics about data collection jobs
    
    Returns counts by status, source, and total documents collected.
    """
    try:
        stats = await controller.get_statistics(user_id=user_id)
        return StatisticsResponse(**stats)
    
    except Exception as e:
        logger.error(f"Failed to get collection statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@router.post("/jobs/{job_id}/scrapers/{scraper_id}/{action}")
async def control_scraper(
    job_id: UUID,
    scraper_id: str,
    action: Literal["pause", "resume", "stop"],
) -> dict[str, Any]:
    """
    Pause, resume or stop one scraper of a running collection. A stopped
    scraper keeps the documents it collected; its unused share of the limit
    goes to the other scrapers.
    """
    from backend.dependencies.controller import get_orchestrator

    try:
        return await get_orchestrator().control_scraper(job_id, scraper_id, action)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
