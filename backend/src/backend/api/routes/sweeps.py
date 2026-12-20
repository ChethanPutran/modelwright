"""Sweeps (d21 "Sweeps"): hyperparameter sweeps over a training recipe, their trials, pause/resume/stop and
training the best configuration. The logic is in ``core/features/sweeps``; sweeps belong to the request's project."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from backend.api.schemas.forms import CreateForm
from backend.api.schemas.recipes import ExecutionAccepted
from backend.api.schemas.sweeps import Sweep, SweepCreate, SweepRename, SweepTrial
from backend.controllers import create_forms
from backend.core.features.sweeps import SweepError, SweepNotFoundError, SweepService, SweepStateError
from backend.core.features.training.recipes import RecipeError, RecipeNotFoundError
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.training import get_sweep_service

router = APIRouter(prefix="/sweeps", tags=["sweeps"])


def _not_found(sweep_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Sweep {sweep_id} not found")


@router.get("", response_model=list[Sweep])
async def list_sweeps(request: Request, sweeps: SweepService = Depends(get_sweep_service)) -> list[dict[str, Any]]:
    """Sweeps of the current project, newest first."""
    return await sweeps.list_sweeps(current_project(request))


@router.post("", response_model=Sweep, status_code=201)
async def create_sweep(
    body: SweepCreate, request: Request, sweeps: SweepService = Depends(get_sweep_service)
) -> dict[str, Any]:
    """Create a sweep over a recipe and start its trials."""
    principal = current_principal(request)
    try:
        return await sweeps.create(
            current_project(request), body.model_dump(), principal.user_id or principal.subject, principal.name
        )
    except RecipeNotFoundError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown recipe {body.recipe_id}") from exc
    except (SweepError, RecipeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/forms/create", response_model=CreateForm)
async def get_create_form() -> CreateForm:
    """The fields of the New Sweep dialog."""
    return create_forms.sweep_form()


@router.get("/forms/rename", response_model=CreateForm)
async def get_rename_form() -> CreateForm:
    """The field of the Rename Sweep dialog."""
    return create_forms.sweep_rename_form()


@router.get("/{sweep_id}", response_model=Sweep)
async def get_sweep(
    sweep_id: str, request: Request, sweeps: SweepService = Depends(get_sweep_service)
) -> dict[str, Any]:
    """The sweep's header and summary tiles."""
    try:
        return await sweeps.get(current_project(request), sweep_id)
    except SweepNotFoundError as exc:
        raise _not_found(sweep_id) from exc


@router.patch("/{sweep_id}", response_model=Sweep)
async def rename_sweep(
    sweep_id: str, body: SweepRename, request: Request, sweeps: SweepService = Depends(get_sweep_service)
) -> dict[str, Any]:
    """Rename the sweep."""
    try:
        before = await sweeps.get(current_project(request), sweep_id)
        renamed = await sweeps.rename(current_project(request), sweep_id, body.name)
    except SweepNotFoundError as exc:
        raise _not_found(sweep_id) from exc
    except SweepError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    annotate(
        request,
        resource_label=renamed["name"],
        summary="sweep renamed",
        changes={"name": (before["name"], renamed["name"])},
    )
    return renamed


@router.get("/{sweep_id}/trials", response_model=list[SweepTrial])
async def get_trials(
    sweep_id: str, request: Request, sweeps: SweepService = Depends(get_sweep_service)
) -> list[dict[str, Any]]:
    """All trials of the sweep, by number."""
    try:
        return await sweeps.trials(current_project(request), sweep_id)
    except SweepNotFoundError as exc:
        raise _not_found(sweep_id) from exc


@router.delete("/{sweep_id}", status_code=204)
async def delete_sweep(sweep_id: str, request: Request, sweeps: SweepService = Depends(get_sweep_service)) -> Response:
    """Delete a finished (completed, stopped or failed) sweep and its trials; the runs of its trials are kept."""
    try:
        sweep = await sweeps.delete(current_project(request), sweep_id)
    except SweepNotFoundError as exc:
        raise _not_found(sweep_id) from exc
    except SweepStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    annotate(request, resource_label=str(sweep.get("name") or sweep_id), summary="sweep deleted")
    return Response(status_code=204)


@router.post("/{sweep_id}/train-best", response_model=ExecutionAccepted, status_code=202)
async def train_best(
    sweep_id: str, request: Request, sweeps: SweepService = Depends(get_sweep_service)
) -> dict[str, Any]:
    """Run the recipe with the best completed trial's parameters (all epochs, no pruning)."""
    try:
        execution_id = await sweeps.train_best(current_project(request), sweep_id, current_principal(request).user_id)
    except SweepNotFoundError as exc:
        raise _not_found(sweep_id) from exc
    except SweepStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RecipeNotFoundError as exc:
        raise HTTPException(status_code=409, detail="The sweep's recipe no longer exists") from exc
    except RecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"execution_id": execution_id}


@router.post("/{sweep_id}/{action}", response_model=Sweep)
async def control_sweep(
    sweep_id: str, action: str, request: Request, sweeps: SweepService = Depends(get_sweep_service)
) -> dict[str, Any]:
    """Pause, resume or stop the sweep (action: pause | resume | stop)."""
    try:
        return await sweeps.control(current_project(request), sweep_id, action)
    except SweepNotFoundError as exc:
        raise _not_found(sweep_id) from exc
    except SweepError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SweepStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
