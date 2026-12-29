"""Experiments (d21 "Experiments"): train several model graphs with the same data, settings and seeds, and say whether
one is better. The logic is in ``core/features/experiments``; experiments belong to the request's project."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.schemas.base import Page
from backend.api.schemas.experiments import (
    Experiment,
    ExperimentAccepted,
    ExperimentCreate,
    ExperimentEstimate,
    ExperimentSummary,
)
from backend.core.features.experiments import (
    ExperimentError,
    ExperimentNotFoundError,
    ExperimentService,
    ExperimentStateError,
)
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.training import get_experiment_service

router = APIRouter(prefix="/experiments", tags=["experiments"])


def _not_found(experiment_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")


@router.get("", response_model=Page[ExperimentSummary])
async def list_experiments(
    request: Request,
    limit: int = Query(50, ge=1, le=200, description="experiments per page"),
    cursor: int = Query(0, ge=0, description="next_cursor of the page before"),
    experiments: ExperimentService = Depends(get_experiment_service),
) -> dict[str, Any]:
    """Experiments of the project, newest first."""
    items, more = await experiments.page(current_project(request), limit, cursor)
    return {"items": items, "next_cursor": str(cursor + limit) if more else None}


@router.post("", response_model=ExperimentAccepted, status_code=201)
async def create_experiment(
    body: ExperimentCreate, request: Request, experiments: ExperimentService = Depends(get_experiment_service)
) -> dict[str, Any]:
    """Start one run for every arm and seed, on the same data and validation split."""
    principal = current_principal(request)
    try:
        return await experiments.create(
            current_project(request), body.model_dump(), principal.user_id or principal.subject
        )
    except ExperimentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/estimate", response_model=ExperimentEstimate)
async def estimate_experiment(
    body: ExperimentCreate, request: Request, experiments: ExperimentService = Depends(get_experiment_service)
) -> dict[str, Any]:
    """How long the same request would take, with each arm's size and compute; nothing is started."""
    try:
        return await experiments.estimate(current_project(request), body.model_dump())
    except ExperimentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{experiment_id}", response_model=Experiment)
async def get_experiment(
    experiment_id: str, request: Request, experiments: ExperimentService = Depends(get_experiment_service)
) -> dict[str, Any]:
    """An experiment with its runs, each arm's mean and interval, and the difference to the baseline."""
    try:
        return await experiments.get(current_project(request), experiment_id)
    except ExperimentNotFoundError as exc:
        raise _not_found(experiment_id) from exc


@router.post("/{experiment_id}/{action}", response_model=Experiment)
async def control_experiment(
    experiment_id: str, action: str, request: Request, experiments: ExperimentService = Depends(get_experiment_service)
) -> dict[str, Any]:
    """Pause, resume or stop the whole experiment (action: pause | resume | stop); finished runs are kept."""
    try:
        return await experiments.control(current_project(request), experiment_id, action)
    except ExperimentNotFoundError as exc:
        raise _not_found(experiment_id) from exc
    except ExperimentStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ExperimentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
