"""Automations (d21 "Automations", ISS-0109): the catalog, CRUD, Run Now and the run history. HTTP only; the logic
is in the plugin ``plugins/modelwright-automations``, without which every route answers 501 naming it. The scheduler runs in
the lifespan."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from backend.api.schemas.automations import (
    Automation,
    AutomationCatalog,
    AutomationRun,
    AutomationSummary,
    AutomationTemplate,
    AutomationToggle,
    AutomationWrite,
)
from backend.api.schemas.base import Page
from backend.core.features.automations import (
    AutomationConflictError,
    AutomationError,
    AutomationNotFoundError,
    AutomationService,
)
from backend.core.features.workspace.people import actor_of
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.studio import get_automation_service

router = APIRouter(prefix="/automations", tags=["automations"])
MAX_PAGE = 100


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, AutomationNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, AutomationConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


ERRORS = (AutomationNotFoundError, AutomationConflictError, AutomationError)


@router.get("/catalog", response_model=AutomationCatalog)
async def get_catalog(service: AutomationService = Depends(get_automation_service)) -> AutomationCatalog:
    """Trigger, condition and action types with their form fields."""
    return AutomationCatalog.model_validate(service.catalog())


@router.get("/templates", response_model=list[AutomationTemplate])
async def get_templates(service: AutomationService = Depends(get_automation_service)) -> list[AutomationTemplate]:
    """Starting points: common automations with their trigger, conditions and actions filled in."""
    return [AutomationTemplate.model_validate(t) for t in service.templates()]


@router.get("", response_model=list[AutomationSummary])
async def list_automations(
    request: Request, service: AutomationService = Depends(get_automation_service)
) -> list[AutomationSummary]:
    """Automations of the current project (sidebar list)."""
    return [AutomationSummary.model_validate(a) for a in await service.list(current_project(request))]


@router.post("", response_model=Automation, status_code=201)
async def create_automation(
    body: AutomationWrite, request: Request, service: AutomationService = Depends(get_automation_service)
) -> Automation:
    """Create an automation (+ New and Duplicate)."""
    try:
        created = await service.create(
            current_project(request), body.model_dump(by_alias=True), actor_of(current_principal(request))
        )
    except ERRORS as exc:
        raise _error(exc) from exc
    return Automation.model_validate(created)


@router.get("/{automation_id}", response_model=Automation)
async def get_automation(
    automation_id: str, request: Request, service: AutomationService = Depends(get_automation_service)
) -> Automation:
    """One automation with its next scheduled checks."""
    try:
        return Automation.model_validate(await service.get(current_project(request), automation_id))
    except ERRORS as exc:
        raise _error(exc) from exc


@router.put("/{automation_id}", response_model=Automation)
async def save_automation(
    automation_id: str,
    body: AutomationWrite,
    request: Request,
    service: AutomationService = Depends(get_automation_service),
) -> Automation:
    """Save (optimistic concurrency: base_revision)."""
    try:
        saved = await service.save(current_project(request), automation_id, body.model_dump(by_alias=True))
    except ERRORS as exc:
        raise _error(exc) from exc
    return Automation.model_validate(saved)


@router.patch("/{automation_id}", response_model=AutomationSummary)
async def toggle_automation(
    automation_id: str,
    body: AutomationToggle,
    request: Request,
    service: AutomationService = Depends(get_automation_service),
) -> AutomationSummary:
    """Enable or pause."""
    try:
        return AutomationSummary.model_validate(
            await service.toggle(current_project(request), automation_id, body.enabled)
        )
    except ERRORS as exc:
        raise _error(exc) from exc


@router.delete("/{automation_id}", status_code=204)
async def delete_automation(
    automation_id: str, request: Request, service: AutomationService = Depends(get_automation_service)
) -> Response:
    """Delete an automation and its run history."""
    try:
        await service.delete(current_project(request), automation_id)
    except ERRORS as exc:
        raise _error(exc) from exc
    return Response(status_code=204)


@router.post("/{automation_id}/runs", response_model=AutomationRun, status_code=202)
async def run_automation_now(
    automation_id: str, request: Request, service: AutomationService = Depends(get_automation_service)
) -> AutomationRun:
    """Run Now: evaluate the conditions and run the actions immediately."""
    try:
        return AutomationRun.model_validate(await service.run_now(current_project(request), automation_id))
    except ERRORS as exc:
        raise _error(exc) from exc


@router.get("/{automation_id}/runs", response_model=Page[AutomationRun])
async def list_automation_runs(
    automation_id: str,
    request: Request,
    limit: int = Query(20, ge=1, le=MAX_PAGE),
    cursor: str | None = Query(None),
    service: AutomationService = Depends(get_automation_service),
) -> Page[AutomationRun]:
    """Run history, newest first."""
    try:
        page = await service.runs(current_project(request), automation_id, limit, cursor)
    except ERRORS as exc:
        raise _error(exc) from exc
    return Page[AutomationRun].model_validate(page)
