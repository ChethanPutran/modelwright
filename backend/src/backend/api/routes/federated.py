"""Federated learning routes (d21 Federated): create a simulated federated job, follow its rounds and contributions,
change its settings and pause, resume or stop it.

Contracts: ``api/schemas/federated.py``. Jobs are kept by ``core/features/federated``; the plugin
``plugins/modelwright-federated`` runs them, and without it every route answers 501 naming it.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from backend.api.schemas.federated import (
    FederatedContribution,
    FederatedJob,
    FederatedJobCreate,
    FederatedOptions,
    FederatedRound,
    FederatedSettings,
)
from backend.core.features.federated import (
    FEDERATED,
    FederatedConflictError,
    FederatedError,
    FederatedJobNotFoundError,
    FederatedService,
    get_federated_store,
)
from backend.core.platform.features import FeatureUnavailableError, get_feature
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal

router = APIRouter(tags=["federated"])

_service: FederatedService | None = None


def get_federated_service() -> FederatedService:
    """One service per process (it owns the job tasks), rebuilt when the database behind it changes; 501 naming the
    plugin when none provides it."""
    global _service
    try:
        feature = get_feature(FEDERATED)
    except FeatureUnavailableError as exc:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(exc)) from exc
    store = get_federated_store()
    if _service is None or _service.store is not store:
        _service = feature.service(store)
    return _service


async def shutdown_federated_service() -> None:
    """Shutdown: stop the running jobs' tasks."""
    global _service
    if _service is not None:
        await _service.shutdown()
    _service = None


def _http(exc: Exception) -> HTTPException:
    if isinstance(exc, FederatedJobNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, FederatedConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/federated/options", response_model=FederatedOptions)
async def federated_options(service: FederatedService = Depends(get_federated_service)) -> dict[str, Any]:
    """Aggregation methods, limits, defaults and privacy options of the settings panel."""
    return service.options()


@router.post("/federated-jobs", response_model=FederatedJob, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    body: FederatedJobCreate,
    project_id: str = Depends(auth.current_project),
    principal: Principal = Depends(auth.current_principal),
    service: FederatedService = Depends(get_federated_service),
) -> dict[str, Any]:
    """Create a federated job over simulated sites and start it in the background."""
    try:
        return service.view(await service.create(project_id, body.model_dump(), principal.name))
    except FederatedError as exc:
        raise _http(exc) from exc


@router.get("/federated-jobs", response_model=list[FederatedJob])
async def list_jobs(
    project_id: str = Depends(auth.current_project),
    service: FederatedService = Depends(get_federated_service),
) -> list[dict[str, Any]]:
    """Federated jobs of the current project, newest first."""
    return [service.view(job) for job in await service.list_jobs(project_id)]


@router.get("/federated-jobs/{job_id}", response_model=FederatedJob)
async def get_job(
    job_id: str,
    project_id: str = Depends(auth.current_project),
    service: FederatedService = Depends(get_federated_service),
) -> dict[str, Any]:
    """Header, sites with status, settings and the privacy budget spent."""
    try:
        return service.view(await service.get(project_id, job_id))
    except FederatedJobNotFoundError as exc:
        raise _http(exc) from exc


@router.get("/federated-jobs/{job_id}/rounds", response_model=list[FederatedRound])
async def list_rounds(
    job_id: str,
    project_id: str = Depends(auth.current_project),
    service: FederatedService = Depends(get_federated_service),
) -> list[dict[str, Any]]:
    """Global model accuracy by round."""
    try:
        return await service.rounds(project_id, job_id)
    except FederatedJobNotFoundError as exc:
        raise _http(exc) from exc


@router.get("/federated-jobs/{job_id}/rounds/{round_number}/contributions", response_model=list[FederatedContribution])
async def list_contributions(
    job_id: str,
    round_number: int,
    project_id: str = Depends(auth.current_project),
    service: FederatedService = Depends(get_federated_service),
) -> list[dict[str, Any]]:
    """Each site's part in a round."""
    try:
        return await service.contributions(project_id, job_id, round_number)
    except FederatedJobNotFoundError as exc:
        raise _http(exc) from exc


@router.patch("/federated-jobs/{job_id}/settings", response_model=FederatedJob)
async def update_settings(
    job_id: str,
    body: FederatedSettings,
    project_id: str = Depends(auth.current_project),
    service: FederatedService = Depends(get_federated_service),
) -> dict[str, Any]:
    """Change a live job's settings; they apply from the next round."""
    try:
        return service.view(await service.update_settings(project_id, job_id, body.model_dump()))
    except (FederatedError, FederatedJobNotFoundError) as exc:
        raise _http(exc) from exc


@router.post("/federated-jobs/{job_id}/{action}", response_model=FederatedJob)
async def control_job(
    job_id: str,
    action: str,
    project_id: str = Depends(auth.current_project),
    service: FederatedService = Depends(get_federated_service),
) -> dict[str, Any]:
    """Pause, resume or stop a live job (action: pause|resume|stop)."""
    try:
        return service.view(await service.control(project_id, job_id, action))
    except (FederatedError, FederatedJobNotFoundError) as exc:
        raise _http(exc) from exc
