# app/api/routes/deployment.py
"""Deployment routes: deployment jobs, running model servers, targets and frameworks."""

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from backend.api.models import (
    ExecutionStatusResponse,
    JobCreationResponse,
    JobStatusResponse,
    ListJobsResponse,
    ListResourcesResponse,
    StartDeploymentRequest,
    StatisticsResponse,
)
from backend.api.schemas.deployment import (
    DEPLOYMENTS_EXAMPLE,
    CreatedDeploymentKey,
    CreateDeploymentKeyRequest,
    DeploymentDeleteResponse,
    DeploymentDetail,
    DeploymentKey,
    DeploymentPolicyResult,
    DeploymentPolicyUpdate,
    DeploymentSummary,
    DeploymentTryRequest,
    DeploymentTryResponse,
)
from backend.controllers.deployment_controller import DeploymentController
from backend.core.engines.ml.serving.cloud.base import CloudConfigError, CloudCredentialsError
from backend.core.engines.ml.serving.deploy import DeploymentError
from backend.core.engines.ml.serving.logs import DEFAULT_TAIL, MAX_TAIL
from backend.core.features.deployment import inputs as stored_inputs
from backend.core.features.deployment.deployments import (
    DeploymentNotFoundError,
    DeploymentRequestError,
    Deployments,
    push_policy,
)
from backend.core.features.deployment.keys import KeyLimitError, KeyNotFoundError, KeyStore, get_key_store
from backend.core.tenancy.audit import events as audit_events
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.core.tenancy.identity.store import Principal
from backend.core.tenancy.projects import DEFAULT_PROJECT
from backend.dependencies.controller import get_deployment_controller
from backend.dependencies.ship import get_deployments

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/deployment", tags=["deployment"])

def _caller(http_request: Request) -> str:
    """Who started the job: the authenticated user, else the token or the anonymous caller."""
    principal = current_principal(http_request)
    return principal.user_id or principal.subject


@router.post("/add", response_model=JobCreationResponse)
async def create_deployment_job(
    request: StartDeploymentRequest,
    http_request: Request,
    controller: DeploymentController = Depends(get_deployment_controller)
) -> JobCreationResponse:
    """Create a deployment job"""
    try:
        # Create the job
        result = await controller.add_job(
            model_path=request.config.model_path,
            serving_framework=request.config.serving_framework,
            deployment_target=request.config.deployment_target,
            config=request.config,
            user_id=_caller(http_request),
            tags=request.tags,
            auto_execute=request.auto_execute,
        )
        return JobCreationResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Failed to create deployment job: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/execute/{job_id}", response_model=ExecutionStatusResponse)
async def execute_deployment_job(
    job_id: str,
    controller: DeploymentController = Depends(get_deployment_controller)
) -> ExecutionStatusResponse:
    """Execute an existing deployment job"""
    try:
        result = await controller.execute_job(job_id)
        
        if result.get("error"):
            raise HTTPException(status_code=404, detail=result["error"])
        
        return ExecutionStatusResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to execute deployment job: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def get_deployment_status(
    job_id: str,
    controller: DeploymentController = Depends(get_deployment_controller)
) -> JobStatusResponse:
    """Get deployment job status"""
    status = await controller.get_job_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**status)


@router.get("/jobs", response_model=ListJobsResponse)
async def list_deployment_jobs(
    status: str | None = Query(None, description="Filter by job status"),
    serving_framework: str | None = Query(None, description="Filter by serving framework"),
    user_id: str | None = Query(None, description="Filter by user ID"),
    limit: int = Query(50, ge=1, le=100, description="Number of jobs to return"),
    offset: int = Query(0, ge=0, description="Number of jobs to skip"),
    controller: DeploymentController = Depends(get_deployment_controller)
) -> ListJobsResponse:
    """List all deployment jobs with pagination and filters"""
    result = await controller.list_jobs(
        status=status,
        serving_framework=serving_framework,
        user_id=user_id,
        limit=limit,
        offset=offset
    )
    return ListJobsResponse(**result)


@router.get("/active", response_model=list[dict[str, Any]])
async def list_active_deployments(
    controller: DeploymentController = Depends(get_deployment_controller)
) -> list[dict[str, Any]]:
    """List all active deployments"""
    jobs = await controller.list_jobs()
    active_deployments = [job for job in jobs.get("jobs", []) if job.get("status") == "deployed"]
    return active_deployments


# @router.delete("/{deployment_id}", response_model=Dict[str, Any])
# async def undeploy_model(
#     deployment_id: str,
#     controller: DeploymentController = Depends(get_deployment_controller)
# ):
#     """Undeploy a model"""
#     undeployed = await controller.undeploy_model(deployment_id)
#     if undeployed:
#         return {"status": "undeployed", "deployment_id": deployment_id}
#     raise HTTPException(status_code=404, detail="Deployment not found")


@router.delete("/jobs/{job_id}", response_model=dict[str, Any])
async def cancel_deployment_job(
    job_id: str,
    controller: DeploymentController = Depends(get_deployment_controller)
) -> dict[str, Any]:
    """Cancel a deployment job"""
    cancelled = await controller.cancel_job(job_id)
    if cancelled:
        return {"message": "Job cancelled successfully", "job_id": job_id}
    raise HTTPException(status_code=400, detail="Job cannot be cancelled or not found")


@router.get("/statistics", response_model=StatisticsResponse)
async def get_deployment_statistics(
    user_id: str | None = Query(None, description="Filter by user ID"),
    controller: DeploymentController = Depends(get_deployment_controller)
) -> StatisticsResponse:
    """Get deployment statistics"""
    try:
        stats = await controller.get_statistics(user_id=user_id)
        return StatisticsResponse(**stats)
    except Exception as e:
        logger.error(f"Failed to get deployment statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/targets",  response_model=ListResourcesResponse)
async def get_deployment_targets(
) -> ListResourcesResponse:
    """Get available deployment targets"""
    return ListResourcesResponse(
        items=[
        {"name": "local", "description": "Deploy on local machine"},
        {"name": "cloud", "description": "Deploy on cloud platforms (AWS, GCP, Azure)"},
        {"name": "edge", "description": "Deploy on edge devices (NVIDIA Jetson, Raspberry Pi)"}
    ],
    user_id=None,
    status="success",
    message="Available deployment targets retrieved successfully",
    error=None,
    tags=[]
    )


@router.get("/frameworks", response_model=ListResourcesResponse)
async def get_serving_frameworks(
) -> ListResourcesResponse:
    """Get available serving frameworks"""
    return ListResourcesResponse(
        items=[
            {"name": "torchserve", "description": "TorchServe"},
            {"name": "tensorflow-serving", "description": "TensorFlow Serving"},
            {"name": "onnx", "description": "ONNX Runtime"}
        ],
        user_id=None,
        status="success",   
        message="Available serving frameworks retrieved successfully",
        error=None,
        tags=[]
    )

# ---------------------------------------------------------------- containers

async def _deployment_project(deployment_id: str | None) -> str:
    """The project of the deployment step (its id is the job id); ``default`` for one with no job record."""
    from backend.dependencies.controller import get_orchestrator

    record = await get_orchestrator().job_record(deployment_id) if deployment_id else None
    return str((record or {}).get("project_id") or DEFAULT_PROJECT)


@router.get("/containers")
async def list_model_containers(http_request: Request) -> dict[str, Any]:
    """Model server containers started by the current project's deployment steps."""
    import asyncio

    from backend.core.engines.ml.serving.deploy import DeploymentError
    from backend.core.features.deployment.deployer import get_deployer

    try:
        containers = await asyncio.to_thread(get_deployer().list_deployments)
    except DeploymentError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    project_id = current_project(http_request)
    return {"containers": [c for c in containers if await _deployment_project(c.get("deployment_id")) == project_id]}


@router.delete("/containers/{deployment_id}")
async def remove_model_containers(
    deployment_id: str, http_request: Request, remove_image: bool = False
) -> dict[str, Any]:
    """Stop and remove a deployment's containers (and optionally its image); only the current project's."""
    import asyncio

    from backend.core.engines.ml.serving.deploy import DeploymentError
    from backend.core.features.deployment.deployer import get_deployer
    from backend.dependencies.controller import get_orchestrator

    not_found = HTTPException(status_code=404, detail=f"Deployment {deployment_id} not found")
    if await _deployment_project(deployment_id) != current_project(http_request):
        raise not_found
    try:
        if await get_orchestrator().job_record(deployment_id) is None:
            # A container with no job record counts as the default project's; an id that is neither is unknown.
            listed = await asyncio.to_thread(get_deployer().list_deployments)
            if deployment_id not in {c.get("deployment_id") for c in listed}:
                raise not_found
        return await asyncio.to_thread(get_deployer().remove, deployment_id, remove_image)
    except DeploymentError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


# ---------------------------------------------------------------- deployments (d21 Deployments)


def _deployment_error(exc: Exception) -> HTTPException:
    if isinstance(exc, DeploymentNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, CloudCredentialsError | CloudConfigError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, DeploymentError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get(
    "/deployments",
    response_model=list[DeploymentSummary],
    responses={200: {"content": {"application/json": {"example": DEPLOYMENTS_EXAMPLE}}}},
)
async def list_deployments(
    http_request: Request,
    limit: int | None = Query(None, ge=1, le=500, description="Page size; omitted = every deployment"),
    offset: int = Query(0, ge=0, description="Deployments to skip"),
    deployments: Deployments = Depends(get_deployments),
) -> list[dict[str, Any]]:
    """Deployments of the current project with model, target, status and replica readiness, newest first."""
    found = await deployments.list_deployments(current_project(http_request))
    return found[offset:] if limit is None else found[offset : offset + limit]


@router.get("/deployments/{deployment_id}", response_model=DeploymentDetail)
async def get_deployment(
    deployment_id: str, http_request: Request, deployments: Deployments = Depends(get_deployments)
) -> dict[str, Any]:
    """One deployment: summary, health probe, routes, auth and usage snippet ('latest' = the newest one)."""
    try:
        return await deployments.detail(current_project(http_request), deployment_id)
    except DeploymentNotFoundError as exc:
        raise _deployment_error(exc) from exc


@router.get("/deployments/{deployment_id}/logs")
async def deployment_logs(
    deployment_id: str,
    http_request: Request,
    replica: str | None = Query(None, description="one container or pod; all when empty"),
    tail: int = Query(DEFAULT_TAIL, ge=1, le=MAX_TAIL, description="lines of each server's output already written"),
    follow: bool = Query(True, description="keep the stream open and send new lines as they come"),
    deployments: Deployments = Depends(get_deployments),
) -> StreamingResponse:
    """The deployment's Live logs (D26 §4) as server-sent events: ``phase`` (``startup``, then ``live``), ``line``
    ({source: startup | container, replica, at, level, text}) and ``notice`` (why the servers' output cannot be
    shown). The startup part is the deployment step's run log, followed while it deploys; the live part is the model
    servers' stdout and stderr. A comment line every 15 s keeps proxies from closing a quiet stream."""
    stop = threading.Event()
    events = deployments.log_events(current_project(http_request), deployment_id, replica, tail, follow, stop)
    try:
        first = await anext(events)  # a missing deployment is a 404 before the stream opens
    except DeploymentNotFoundError as exc:
        raise _deployment_error(exc) from exc

    async def frames() -> AsyncIterator[str]:
        try:
            pending: tuple[str, dict[str, Any]] | None = first
            while True:
                yield ": keep-alive\n\n" if pending is None else _sse(*pending)
                if await http_request.is_disconnected():
                    break
                try:
                    pending = await anext(events)
                except StopAsyncIteration:
                    break
        finally:
            stop.set()
            await events.aclose()

    return StreamingResponse(
        frames(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/deployments/{deployment_id}/restart", response_model=DeploymentSummary, status_code=202)
async def restart_deployment(
    deployment_id: str, http_request: Request, deployments: Deployments = Depends(get_deployments)
) -> dict[str, Any]:
    """Restart all replicas of a Docker deployment."""
    project_id = current_project(http_request)
    try:
        summary = await deployments.restart(project_id, deployment_id)
    except (DeploymentNotFoundError, DeploymentRequestError, DeploymentError) as exc:
        raise _deployment_error(exc) from exc
    # A restarted container starts from its deploy-time policy: give it the per-user keys again (until then it
    # refuses them, never accepts more than it should).
    _, problem = await _apply_keys(deployments, project_id, summary["deployment_id"], get_key_store())
    if problem:
        logger.warning("Deployment %s restarted, but its keys were not pushed: %s", deployment_id, problem)
    return summary


@router.post("/deployments/{deployment_id}/stop", response_model=DeploymentSummary)
async def stop_deployment(
    deployment_id: str, http_request: Request, deployments: Deployments = Depends(get_deployments)
) -> dict[str, Any]:
    """Stop a Docker deployment's containers, or scale a Kubernetes one to 0; the image and the keys are kept (Start
    brings it back)."""
    try:
        return await deployments.stop(current_project(http_request), deployment_id)
    except (DeploymentNotFoundError, DeploymentRequestError, DeploymentError) as exc:
        raise _deployment_error(exc) from exc


@router.post("/deployments/{deployment_id}/start", response_model=DeploymentSummary)
async def start_deployment(
    deployment_id: str, http_request: Request, deployments: Deployments = Depends(get_deployments)
) -> dict[str, Any]:
    """Start a stopped deployment (Docker, or Kubernetes scaled back to its replicas) and wait until it is ready;
    per-user keys are given to it again."""
    project_id = current_project(http_request)
    try:
        summary = await deployments.start(project_id, deployment_id)
    except (DeploymentNotFoundError, DeploymentRequestError, DeploymentError) as exc:
        raise _deployment_error(exc) from exc
    _, problem = await _apply_keys(deployments, project_id, summary["deployment_id"], get_key_store())
    if problem:
        logger.warning("Deployment %s started, but its keys were not pushed: %s", deployment_id, problem)
    return summary


@router.patch("/deployments/{deployment_id}/policy", response_model=DeploymentPolicyResult)
async def update_deployment_policy(
    deployment_id: str,
    body: DeploymentPolicyUpdate,
    http_request: Request,
    principal: Principal = Depends(current_principal),
    deployments: Deployments = Depends(get_deployments),
) -> dict[str, Any]:
    """Change the limits, CORS and stored-input settings of a running deployment without deploying again: they are
    kept and pushed to every replica, which applies them at once (ISS-0552)."""
    project_id = current_project(http_request)
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=400, detail="Send at least one setting to change")
    try:
        step = await deployments.step(project_id, deployment_id)
        policy = await deployments.update_policy(project_id, str(step["job_id"]), changes, principal.name)
    except (DeploymentNotFoundError, DeploymentRequestError) as exc:
        raise _deployment_error(exc) from exc
    before = step.get("settings") or {}
    audit_events.annotate(
        http_request, action="deployment_policy_changed", resource_id=deployment_id,
        summary="changed the serving settings " + ", ".join(sorted(changes)),
        changes={name: (str(before[name]) if name in before else None, str(policy[name])) for name in sorted(changes)},
    )
    applied, problem = await _apply_keys(deployments, project_id, str(step["job_id"]), get_key_store())
    return {"policy": policy, "applied_to": applied, "problem": problem}


@router.post("/deployments/{deployment_id}/routing-token", response_model=DeploymentSummary)
async def reissue_routing_token(
    deployment_id: str, http_request: Request, deployments: Deployments = Depends(get_deployments)
) -> dict[str, Any]:
    """Upgrade a Docker deployment for rollouts in place (ISS-0165): issue a new routing token, rebuild its image with
    the current model server and recreate its replicas on the same ports. Deployments made before rollouts existed
    need this once before a rollout; on a newer one it rotates the token. Replicas restart one at a time."""
    try:
        return await deployments.reissue_routing_token(current_project(http_request), deployment_id)
    except (DeploymentNotFoundError, DeploymentRequestError, DeploymentError) as exc:
        raise _deployment_error(exc) from exc


@router.post("/deployments/{deployment_id}/predict", response_model=DeploymentTryResponse)
async def try_deployment(
    deployment_id: str,
    body: DeploymentTryRequest,
    http_request: Request,
    deployments: Deployments = Depends(get_deployments),
) -> dict[str, Any]:
    """'Try it': send one request to the model server with the deployment's API key."""
    try:
        return await deployments.try_request(current_project(http_request), deployment_id, body.route, body.body)
    except (DeploymentNotFoundError, DeploymentRequestError, DeploymentError) as exc:
        raise _deployment_error(exc) from exc


@router.delete("/deployments/{deployment_id}", response_model=DeploymentDeleteResponse)
async def delete_deployment(
    deployment_id: str,
    http_request: Request,
    remove_image: bool = Query(False, description="Also delete the deployment's model images"),
    deployments: Deployments = Depends(get_deployments),
) -> dict[str, Any]:
    """Remove a deployment: its cloud endpoint or Docker containers (and, with ``remove_image``, its images) go, an
    active rollout ends, a failed deployment is dismissed and the registry version is free to delete. Removing it
    again answers the same; Kubernetes deployments are removed with kubectl."""
    try:
        return await deployments.delete(current_project(http_request), deployment_id, remove_image)
    except (DeploymentNotFoundError, DeploymentRequestError, DeploymentError, CloudConfigError) as exc:
        raise _deployment_error(exc) from exc


@router.get("/deployments/{deployment_id}/inputs")
async def deployment_inputs(
    deployment_id: str,
    http_request: Request,
    limit: int = Query(50, ge=1, le=500),
    deployments: Deployments = Depends(get_deployments),
) -> dict[str, Any]:
    """The requests the deployment's servers sampled (D26 §5.4), newest first; empty unless ``store_inputs`` is on."""
    project_id = current_project(http_request)
    try:
        step = await deployments.step(project_id, deployment_id)
    except DeploymentNotFoundError as exc:
        raise _deployment_error(exc) from exc
    settings_of = step.get("settings") or {}
    items = await asyncio.to_thread(stored_inputs.read, project_id, str(step["job_id"]), limit)
    return {
        "enabled": bool(settings_of.get("store_inputs")),
        "sample_rate": settings_of.get("store_inputs_sample_rate", 0.1),
        "retention_days": settings_of.get("store_inputs_retention_days", 30),
        "items": items,
    }


# ---- Per-user API keys (D26 §5.2) ----


def _key_error(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyNotFoundError | DeploymentNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, KeyLimitError):
        return HTTPException(status_code=409, detail=str(exc))
    return _deployment_error(exc)


async def _apply_keys(
    deployments: Deployments, project_id: str, deployment_id: str, store: KeyStore
) -> tuple[list[str], str | None]:
    """Give the replicas the deployment's active keys; (the replicas that took them, why not when they could not)."""
    try:
        keys = await store.policy_keys(project_id, deployment_id)
        return await push_policy(deployments, project_id, deployment_id, keys), None
    except (DeploymentRequestError, DeploymentNotFoundError) as exc:
        return [], str(exc)


@router.get("/deployments/{deployment_id}/keys", response_model=list[DeploymentKey])
async def list_deployment_keys(
    deployment_id: str,
    http_request: Request,
    principal: Principal = Depends(current_principal),
    deployments: Deployments = Depends(get_deployments),
) -> list[dict[str, Any]]:
    """The caller's keys of the deployment; an admin sees everyone's."""
    project_id = current_project(http_request)
    try:
        await deployments.step(project_id, deployment_id)
    except DeploymentNotFoundError as exc:
        raise _key_error(exc) from exc
    owner = None if principal.role == "admin" else (principal.user_id or principal.subject)
    return await get_key_store().for_deployment(project_id, deployment_id, owner)


@router.post("/deployments/{deployment_id}/keys", response_model=CreatedDeploymentKey, status_code=201)
async def create_deployment_key(
    deployment_id: str,
    body: CreateDeploymentKeyRequest,
    http_request: Request,
    principal: Principal = Depends(current_principal),
    deployments: Deployments = Depends(get_deployments),
) -> dict[str, Any]:
    """A new key for the caller. Only deployments made with ``require_api_key`` take per-user keys (their containers
    check keys, and fail closed when they restart before getting this one)."""
    project_id = current_project(http_request)
    store = get_key_store()
    try:
        step = await deployments.step(project_id, deployment_id)
        if not (step.get("settings") or {}).get("require_api_key"):
            raise DeploymentRequestError("Per-user keys need a deployment made with require_api_key on")
        view, key = await store.create(
            project_id, str(step["job_id"]), principal.user_id or principal.subject, principal.name, body.name,
            body.expires_in_days, body.rate_limit_per_minute,
        )
    except (KeyLimitError, DeploymentNotFoundError, DeploymentRequestError) as exc:
        raise _key_error(exc) from exc
    audit_events.annotate(
        http_request, action="deployment_key_created", resource_id=deployment_id, resource_label=body.name,
        summary=f"created the key {view['prefix']}… ({body.name})",
    )
    applied, _ = await _apply_keys(deployments, project_id, str(step["job_id"]), store)
    return {**view, "key": key, "applied_to": applied}


@router.delete("/deployments/{deployment_id}/keys/{key_id}", response_model=DeploymentKey)
async def revoke_deployment_key(
    deployment_id: str,
    key_id: str,
    http_request: Request,
    principal: Principal = Depends(current_principal),
    deployments: Deployments = Depends(get_deployments),
) -> dict[str, Any]:
    """Revoke a key (your own; an admin may revoke anyone's). The replicas stop accepting it at once."""
    project_id = current_project(http_request)
    store = get_key_store()
    owner = None if principal.role == "admin" else (principal.user_id or principal.subject)
    try:
        step = await deployments.step(project_id, deployment_id)
        view = await store.revoke(project_id, str(step["job_id"]), key_id, owner)
    except (KeyNotFoundError, DeploymentNotFoundError) as exc:
        raise _key_error(exc) from exc
    audit_events.annotate(
        http_request, action="deployment_key_revoked", resource_id=deployment_id, resource_label=view["name"],
        summary=f"revoked the key {view['prefix']}… ({view['name']})",
    )
    _, problem = await _apply_keys(deployments, project_id, str(step["job_id"]), store)
    if problem:
        logger.warning("Key %s of deployment %s revoked, but the replicas were not told: %s", key_id, deployment_id, problem)
    return view
