"""Projects and their members (ISS-0045, d16 §3, d17 §9.2).

The UI sends the chosen project as ``X-Project-Id``; runs, graphs and datasets are listed and opened within it.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.exc import SQLAlchemyError

from backend.api.schemas.projects import ProjectCandidate, ProjectDetail, ProjectOverview
from backend.controllers.workspace_controller import WorkspaceController
from backend.core.features.collaboration import service
from backend.core.features.collaboration.store import get_collaboration_store
from backend.core.features.samples import SampleProjects
from backend.core.features.workspace.people import actor_of
from backend.core.features.workspace.store import get_workspace_store
from backend.core.pipeline.engine.templates import TemplateNotFound, missing_reason
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import (
    IdentityError,
    IdentityNotFoundError,
    Principal,
    Role,
    get_identity_store,
)
from backend.core.tenancy.project_templates import PROJECT_TEMPLATES, ProjectTemplate
from backend.dependencies.studio import get_sample_projects

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/projects", tags=["projects"])
NEW_MEMBER_ROLE: Role = "developer"  # people picked while creating a project; changed later in Access


class CreateProjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = Field(None, max_length=2000)
    template_id: str | None = Field(None, max_length=64, description="Starting point from GET /projects/templates")
    pipeline_template_id: str | None = Field(
        None, max_length=64, description="Template from GET /pipelines/templates, instead of template_id"
    )

    member_ids: list[str] = Field(
        default_factory=list, max_length=100, description="Users added as developers (GET /projects/candidates)"
    )

    @model_validator(mode="after")
    def _one_template(self) -> CreateProjectRequest:
        if self.template_id and self.pipeline_template_id:
            raise ValueError("Give template_id or pipeline_template_id, not both")
        return self


class UpdateProjectRequest(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=255)
    description: str | None = Field(None, max_length=2000)
    notes: str | None = Field(None, max_length=20000, description="markdown; any writer of the project may save it")


class MemberRequest(BaseModel):
    role: Role


async def _require_project_role(principal: Principal, project_id: str, needed: Role) -> None:
    role = await get_identity_store().project_role(principal, project_id)
    if role is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such project")
    if not principal.acting_as(role).can("admin" if needed == "admin" else "read"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Needs the {needed} role in this project")


@router.get("")
async def list_projects(principal: Principal = Depends(auth.current_principal)) -> list[dict[str, Any]]:
    """The projects the caller can open, each with the role they have there and its run and artifact counts."""
    from backend.api.routes.workspace import get_workspace_controller

    projects = await get_identity_store().projects_for(principal)
    controller = get_workspace_controller()
    for project in projects:
        try:
            project["stats"] = await controller.project_stats(project["id"])
        except (SQLAlchemyError, OSError) as exc:  # a project whose history cannot be read still lists, without counts
            logger.warning("Run statistics of project %s unavailable: %s", project["id"], exc)
    return projects


def _project_templates() -> list[ProjectTemplate]:
    """The starting points; one whose pipeline template a plugin brings is disabled while that plugin is missing."""
    reasons = {t.id: missing_reason(t.pipeline_template_id) for t in PROJECT_TEMPLATES if t.pipeline_template_id}
    return [
        t.model_copy(update={"disabled": True, "disabled_reason": reasons[t.id]}) if reasons.get(t.id) else t
        for t in PROJECT_TEMPLATES
    ]


@router.get("/templates", response_model=list[ProjectTemplate])
async def list_project_templates(principal: Principal = Depends(auth.current_principal)) -> list[ProjectTemplate]:
    """Ways to start a new project: the pipeline it is created with, or the page it opens on."""
    return _project_templates()


CANDIDATE_LIMIT_MAX = 100


@router.get("/candidates", response_model=list[ProjectCandidate])
async def list_new_project_candidates(
    q: str = Query("", max_length=255),
    limit: int = Query(20, ge=1, le=CANDIDATE_LIMIT_MAX),
    principal: Principal = Depends(auth.current_principal),
) -> list[ProjectCandidate]:
    """Enabled users the caller can add to a project they create (name or email prefix); [] with auth off."""
    auth.require(principal, "write")
    if not auth.auth_enabled():
        return []
    needle = q.strip().lower()
    users = await get_identity_store().list_users()
    found = [
        ProjectCandidate(id=u["id"], name=u["name"], email=u["email"])
        for u in users
        if not u["disabled"]
        and u["email"]
        and u["id"] != principal.user_id
        and (not needle or u["name"].lower().startswith(needle) or u["email"].lower().startswith(needle))
    ]
    return found[:limit]


def _pipeline_template_of(body: CreateProjectRequest) -> str | None:
    """The pipeline template the new project is created with; None for an empty one."""
    if body.template_id is None:
        return body.pipeline_template_id
    template = next((t for t in _project_templates() if t.id == body.template_id), None)
    if template is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No project template '{body.template_id}'")
    if template.disabled:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=template.disabled_reason)
    return template.pipeline_template_id


async def _new_members(member_ids: list[str], creator: str) -> list[str]:
    """The users to add to a new project, once each and without its creator; 400 for one that cannot be added."""
    found = [user_id for user_id in dict.fromkeys(member_ids) if user_id != creator]
    for user_id in found:
        user = await get_identity_store().user(user_id)
        if user is None or user["disabled"]:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"No active user {user_id}")
    return found


async def _notify_added(principal: Principal, project_id: str, project_name: str, user_id: str, role: str) -> None:
    await get_collaboration_store().add_notifications(
        project_id,
        [user_id],
        {
            "kind": "added_to_project",
            "category": "info",
            "severity": "info",
            "title": f"You were added to {project_name}",
            "text": f"{principal.name} made you {role} of {project_name}",
            "actor": service.author_of(principal),
            "target": {"kind": "project", "id": project_id, "label": project_name},
        },
    )


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_project(
    body: CreateProjectRequest,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
    contents: SampleProjects = Depends(get_sample_projects),
) -> dict[str, Any]:
    """Developers and above may create projects; the creator becomes the project's admin. With a template, the project
    is created with its saved pipeline (``pipeline_id``) and, where the template needs them, a small generated
    dataset and a model graph sized for it."""
    auth.require(principal, "write")
    pipeline_template = _pipeline_template_of(body)
    try:
        creator = await get_identity_store().user_id_for(principal)
        members = await _new_members(body.member_ids, creator)
        if pipeline_template:
            project = await contents.from_template(
                pipeline_template, body.name, body.description, creator, actor_of(principal) or {}
            )
        else:
            created = await get_identity_store().create_project(body.name, body.description, creator)
            project = {**created, "pipeline_id": None}
    except TemplateNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (IdentityError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    for user_id in members:
        await get_identity_store().set_member(project["id"], user_id, NEW_MEMBER_ROLE)
        await _notify_added(principal, project["id"], project["name"], user_id, NEW_MEMBER_ROLE)
    logger.info("Project %s (%s) created by %s", project["id"], project["name"], principal.subject)
    annotate(request, resource_id=project["id"], resource_label=project["name"])
    return {**project, "role": "admin"}


@router.get("/{project_id}", response_model=ProjectDetail)
async def get_project(project_id: str, principal: Principal = Depends(auth.current_principal)) -> ProjectDetail:
    """One project with the caller's role and its member count (everyone is in the default project)."""
    await _require_project_role(principal, project_id, "viewer")
    store = get_identity_store()
    project = await store.project(project_id)
    role = await store.project_role(principal, project_id)
    if project is None or role is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such project")
    members = await WorkspaceController.members(project_id)
    note = await get_collaboration_store().get_note(project_id, "project", project_id)
    notes = note["markdown"] if note["revision"] else None
    return ProjectDetail.model_validate({**project, "role": role, "member_count": len(members), "notes": notes})


@router.get("/{project_id}/overview", response_model=ProjectOverview)
async def get_project_overview(
    project_id: str,
    metric: str | None = Query(None, max_length=64),
    principal: Principal = Depends(auth.current_principal),
) -> ProjectOverview:
    """KPI tiles, the headline metric per run and the newest runs, from the project's stored runs and datasets."""
    await _require_project_role(principal, project_id, "viewer")
    return ProjectOverview.model_validate(await WorkspaceController().overview(project_id, metric))


@router.patch("/{project_id}")
async def update_project(
    project_id: str,
    body: UpdateProjectRequest,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
) -> dict[str, Any]:
    """Rename a project or change its description (project admins); save its notes (any writer, ISS-0277)."""
    changes_project = body.name is not None or body.description is not None
    role = await get_identity_store().project_role(principal, project_id)
    if role is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such project")
    if changes_project:
        await _require_project_role(principal, project_id, "admin")
    elif not principal.acting_as(role).can("write"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Needs the developer role in this project")
    project = await get_identity_store().project(project_id) or {"id": project_id}
    try:
        if changes_project:
            project = await get_identity_store().update_project(project_id, body.name, body.description)
    except IdentityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    store = get_collaboration_store()
    if body.notes is not None:
        await store.put_note(project_id, "project", project_id, body.notes, None, service.author_of(principal))
        if not changes_project:
            annotate(request, action="note_saved", resource_id=project_id, resource_label="project notes")
    note = await store.get_note(project_id, "project", project_id)
    return {**project, "notes": note["markdown"] if note["revision"] else None}


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(project_id: str, principal: Principal = Depends(auth.current_principal)) -> None:
    """Delete an empty project (project admins). Runs, graphs and datasets must be deleted first: nothing is lost."""
    from backend.api.routes.datasets import get_dataset_controller
    from backend.api.routes.model_studio import get_model_studio_controller
    from backend.dependencies.controller import get_orchestrator

    await _require_project_role(principal, project_id, "admin")
    left = {
        "runs": len(await get_orchestrator().list_executions_with_history(limit=1, project_id=project_id)),
        "model graphs": len(await get_model_studio_controller().list_graphs(project_id)),
        "datasets": len(await get_dataset_controller().list(project_id)),
        "saved pipelines": await get_workspace_store().count_definitions(project_id),
    }
    remaining = [kind for kind, count in left.items() if count]
    if remaining:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"The project still has {', '.join(remaining)}; delete them first",
        )
    try:
        await get_identity_store().delete_project(project_id)
    except IdentityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    logger.info("Project %s deleted by %s", project_id, principal.subject)


@router.get("/{project_id}/members")
async def list_members(project_id: str, principal: Principal = Depends(auth.current_principal)) -> list[dict[str, Any]]:
    await _require_project_role(principal, project_id, "viewer")
    return await get_identity_store().members(project_id)


@router.get("/{project_id}/candidates")
async def list_candidates(
    project_id: str, principal: Principal = Depends(auth.current_principal)
) -> list[dict[str, Any]]:
    """Enabled users a project admin can add (names and emails only)."""
    await _require_project_role(principal, project_id, "admin")
    users = await get_identity_store().list_users()
    return [{"id": u["id"], "name": u["name"], "email": u["email"]} for u in users if not u["disabled"]]


@router.put("/{project_id}/members/{user_id}")
async def set_member(
    project_id: str,
    user_id: str,
    body: MemberRequest,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
) -> dict[str, Any]:
    """Add a user to the project or change their role there (project admins)."""
    await _require_project_role(principal, project_id, "admin")
    try:
        member = await get_identity_store().set_member(project_id, user_id, body.role)
    except IdentityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    logger.info("Project %s: %s is now %s (by %s)", project_id, user_id, body.role, principal.subject)
    if user_id != principal.user_id:
        project = await get_identity_store().project(project_id)
        await _notify_added(principal, project_id, project["name"] if project else project_id, user_id, body.role)
    user = await get_identity_store().user(user_id)
    name = user["name"] if user else user_id
    annotate(request, resource_label=name, summary=f"{name} · {body.role}")
    return member


@router.delete("/{project_id}/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_member(project_id: str, user_id: str, principal: Principal = Depends(auth.current_principal)) -> None:
    await _require_project_role(principal, project_id, "admin")
    try:
        await get_identity_store().remove_member(project_id, user_id)
    except IdentityNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except IdentityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    logger.info("Project %s: %s removed (by %s)", project_id, user_id, principal.subject)
