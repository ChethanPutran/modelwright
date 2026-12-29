"""Project secrets (d21 "Secrets", d17 §8): list metadata, add, edit access, rotate, delete, and the use log.

Secrets belong to the project in ``X-Project-Id``. Maintainers and above manage and list them (``auth.action_for``
maps writes under ``/secrets`` to the maintainer role); values are accepted, encrypted and never returned or logged.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.api.schemas.base import Page
from backend.api.schemas.secrets import (
    Secret,
    SecretCreate,
    SecretKindInfo,
    SecretRotate,
    SecretUpdate,
    SecretUseEvent,
)
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal
from backend.core.tenancy.secrets.crypto import SecretKeyError
from backend.core.tenancy.secrets.formats import SECRET_KINDS, SecretFormatError, validate_secret_value
from backend.core.tenancy.secrets.store import (
    MAX_VALUE_CHARS,
    SecretError,
    SecretExistsError,
    SecretNotFoundError,
    get_secret_store,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/secrets", tags=["secrets"])


def _maintainer(principal: Principal) -> None:
    auth.require(principal, "deploy")


def _check_stages(stages: list[str]) -> None:
    known = {stage["id"] for stage in stage_catalog()}
    unknown = sorted(set(stages) - known)
    if not stages or unknown:
        problem = f"Unknown stages: {', '.join(unknown)}" if unknown else "Choose at least one stage"
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"{problem} (GET /pipelines/stages lists them)"
        )


def _check_value(value: str) -> None:
    if not value or len(value) > MAX_VALUE_CHARS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"A secret value must be 1 to {MAX_VALUE_CHARS} characters",
        )


async def _scope_label(scope: str, execution_id: str | None, project_id: str) -> str:
    """'Project', or 'Run #12 only' for a run of this project (404 for a run of another project or none)."""
    if scope == "project":
        return "Project"
    from backend.dependencies.controller import get_orchestrator

    orchestrator = get_orchestrator()
    if not execution_id or await orchestrator.execution_project(execution_id) != project_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such run in this project")
    number: Any = None
    for run in orchestrator.list_executions(limit=1000, project_id=project_id):
        if str(run.get("execution_id")) == execution_id:
            number = run.get("run_number")
    if number is None and orchestrator.run_store is not None:
        stored = await orchestrator.run_store.get(execution_id) or {}
        number = stored.get("run_number")
    return f"Run #{number} only" if number else f"Run {execution_id[:8]} only"


def _policy_text(secret: dict[str, Any]) -> str:
    return f"{secret['rotation_policy_days']} days" if secret["own_rotation_policy"] else "project default"


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SecretNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, SecretExistsError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, SecretKeyError):
        logger.error("Secrets key problem: %s", exc)
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc))


@router.get("/types", response_model=list[SecretKindInfo])
async def list_secret_types(principal: Principal = Depends(auth.current_principal)) -> list[SecretKindInfo]:
    """The credential kinds the Add secret form offers: what to paste, an example and a suggested name."""
    _maintainer(principal)
    return [SecretKindInfo.model_validate(kind, from_attributes=True) for kind in SECRET_KINDS]


@router.get("", response_model=list[Secret])
async def list_secrets(
    project_id: str = Depends(auth.current_project), principal: Principal = Depends(auth.current_principal)
) -> list[Secret]:
    """Secrets of the project, metadata only (never values)."""
    _maintainer(principal)
    return [Secret.model_validate(s) for s in await get_secret_store().list_secrets(project_id)]


@router.post("", response_model=Secret, status_code=status.HTTP_201_CREATED)
async def create_secret(
    body: SecretCreate,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
) -> Secret:
    """Add a secret: name, value (write-only), scope and the stages that may read it."""
    _maintainer(principal)
    annotate(request, resource_id=body.name, resource_label=body.name)
    _check_stages(body.stages)
    _check_value(body.value)
    if body.kind:
        try:
            validate_secret_value(body.kind, body.value)
        except SecretFormatError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    label = await _scope_label(body.scope, body.execution_id, project_id)
    try:
        secret = await get_secret_store().create(
            project_id,
            body.name,
            body.value,
            body.scope,
            body.execution_id if body.scope == "run" else None,
            label,
            body.stages,
            (principal.user_id or principal.subject, principal.name),
            body.rotation_policy_days,
        )
    except (SecretError, SecretKeyError) as exc:
        raise _http_error(exc) from exc
    annotate(
        request,
        context={
            "scope": label,
            "stages": ", ".join(body.stages),
            "rotation policy": f"{body.rotation_policy_days} days" if body.rotation_policy_days else "project default",
        },
    )
    logger.info("Secret %s created in project %s by %s", body.name, project_id, principal.subject)
    return Secret.model_validate(secret)


@router.get("/usage", response_model=Page[SecretUseEvent])
async def secret_usage(
    limit: int = Query(20, ge=1, le=200),
    cursor: str | None = Query(None, description="from next_cursor"),
    name: str | None = Query(None, description="only this secret"),
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
) -> Page[SecretUseEvent]:
    """Reads by run steps and denied attempts, newest first."""
    _maintainer(principal)
    try:
        items, next_cursor = await get_secret_store().usage(project_id, limit, cursor, name)
    except SecretError as exc:
        raise _http_error(exc) from exc
    return Page[SecretUseEvent](items=[SecretUseEvent.model_validate(i) for i in items], next_cursor=next_cursor)


@router.patch("/{name}", response_model=Secret)
async def update_secret(
    name: str,
    body: SecretUpdate,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
) -> Secret:
    """Change the scope, the stages that may read it or the rotation policy (not the value)."""
    _maintainer(principal)
    if body.stages is not None:
        _check_stages(body.stages)
    label = await _scope_label(body.scope, body.execution_id, project_id) if body.scope else None
    try:
        before, after = await get_secret_store().update(
            project_id,
            name,
            body.scope,
            body.execution_id,
            label,
            body.stages,
            (body.rotation_policy_days,) if "rotation_policy_days" in body.model_fields_set else None,
        )
    except SecretError as exc:
        raise _http_error(exc) from exc
    changes: dict[str, tuple[str | None, str | None]] = {}
    if before["scope_label"] != after["scope_label"]:
        changes["scope"] = (before["scope_label"], after["scope_label"])
    if before["stages"] != after["stages"]:
        changes["stages"] = (", ".join(before["stages"]), ", ".join(after["stages"]))
    if before["own_rotation_policy"] != after["own_rotation_policy"] or (
        after["own_rotation_policy"] and before["rotation_policy_days"] != after["rotation_policy_days"]
    ):
        changes["rotation policy"] = (_policy_text(before), _policy_text(after))
    annotate(request, resource_label=name, changes=changes)
    return Secret.model_validate(after)


@router.post("/{name}/rotate", response_model=Secret)
async def rotate_secret(
    name: str,
    body: SecretRotate,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
) -> Secret:
    """Replace the value and reset the rotation clock."""
    _maintainer(principal)
    _check_value(body.value)
    try:
        secret = await get_secret_store().rotate(project_id, name, body.value)
    except (SecretError, SecretKeyError) as exc:
        raise _http_error(exc) from exc
    annotate(request, resource_label=name, context={"rotation": "manual"})
    logger.info("Secret %s rotated in project %s by %s", name, project_id, principal.subject)
    return Secret.model_validate(secret)


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_secret(
    name: str,
    request: Request,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
) -> Response:
    _maintainer(principal)
    try:
        await get_secret_store().delete(project_id, name)
    except SecretError as exc:
        raise _http_error(exc) from exc
    annotate(request, resource_label=name)
    logger.info("Secret %s deleted from project %s by %s", name, project_id, principal.subject)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
