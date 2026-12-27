"""Sample projects (d21 "Onboarding", ISS-0107): projects that come with generated data and a ready pipeline."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.api.schemas.sample_projects import SampleProject, SampleProjectCreated
from backend.api.schemas.workspace import GuidedProjectStarted
from backend.core.features.samples import SampleNotFoundError, SampleProjects, sample_projects
from backend.core.features.workspace.people import actor_of
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import IdentityError, get_identity_store
from backend.dependencies.studio import get_sample_projects

router = APIRouter(prefix="/sample-projects", tags=["projects"])


@router.get("", response_model=list[SampleProject])
async def list_sample_projects() -> list[SampleProject]:
    """Sample projects that ship with generated data and a ready pipeline."""
    return [SampleProject.model_validate(s) for s in sample_projects()]


@router.post("/guided/start", response_model=GuidedProjectStarted, status_code=201)
async def start_guided_project(
    request: Request, service: SampleProjects = Depends(get_sample_projects)
) -> GuidedProjectStarted:
    """Create the guided project (the caller is its admin) with its data and model graph; the user builds the rest."""
    principal = auth.current_principal(request)
    auth.require(principal, "write")
    try:
        creator = await get_identity_store().user_id_for(principal)
        started = await service.start_guided(creator, actor_of(principal) or {})
    except (IdentityError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    annotate(request, resource_id=started["project_id"], resource_label="Guided project")
    return GuidedProjectStarted.model_validate(started)


@router.post("/{sample_id}/instantiate", response_model=SampleProjectCreated, status_code=202)
async def instantiate_sample_project(
    sample_id: str, request: Request, service: SampleProjects = Depends(get_sample_projects)
) -> SampleProjectCreated:
    """Create a project from a sample: the project (the caller is its admin), its dataset and a saved pipeline."""
    principal = auth.current_principal(request)
    auth.require(principal, "write")
    try:
        creator = await get_identity_store().user_id_for(principal)
        created = await service.instantiate(sample_id, creator, actor_of(principal) or {})
    except SampleNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (IdentityError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    annotate(request, resource_id=created["project"]["id"], resource_label=created["project"]["name"])
    return SampleProjectCreated.model_validate(created)
