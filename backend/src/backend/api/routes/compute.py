"""The Compute screen (d21 "Compute"): executors, machines, utilisation history and the cross-project step queue.

Workspace-wide (``/compute/`` is not project-scoped) and for platform admins only: also the monthly cost report and
machine registration tokens (ISS-0083).
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.api.schemas.compute import (
    COMPUTE_MACHINES_EXAMPLE,
    COMPUTE_QUEUE_EXAMPLE,
    COMPUTE_UTILIZATION_EXAMPLE,
    CloudComputeTargetInfo,
    CloudMachineInfo,
    CloudProvisionRequest,
    ComputeBackend,
    ComputeCostReport,
    Machine,
    MachineEdit,
    MachineRegistration,
    MachineRegistrationRecord,
    MachineUtilizationSeries,
    ProjectQuotaUsage,
    QueueEntry,
    QuotaLimits,
    QuotaOverride,
)
from backend.core.pipeline.compute import service
from backend.core.pipeline.compute.cloud import registry as cloud_registry
from backend.core.pipeline.compute.cloud.base import CloudComputeConfigError, CloudComputeError, ProvisionSpec
from backend.core.pipeline.compute.cloud.provisioning import (
    get_cloud_machine_store,
    provision_machine,
    terminate_machine,
)
from backend.core.pipeline.compute.costs import CostMonthError, cost_report, current_month
from backend.core.pipeline.compute.registration import RegistrationUnavailableError, create_registration
from backend.core.pipeline.compute.registration_store import RegistrationStore
from backend.core.pipeline.compute.samples import SampleStore, get_sample_store
from backend.core.pipeline.engine.quotas import ProjectQuota, get_quota_gate
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal, get_identity_store
from backend.dependencies.admin import get_machine_registrations, get_samples
from backend.dependencies.controller import get_orchestrator
from backend.dependencies.ship import get_run_store

router = APIRouter(prefix="/compute", tags=["compute"])

MAX_HOURS = 168


def _admin(principal: Principal = Depends(auth.current_principal)) -> Principal:
    """The caller, when a platform admin (checked before the stores are resolved)."""
    auth.require(principal, "admin")
    return principal


def _example(value: object) -> dict[int | str, dict[str, object]]:
    return {200: {"content": {"application/json": {"example": value}}}}


@router.get("/backends", response_model=list[ComputeBackend])
async def compute_backends(principal: Principal = Depends(auth.current_principal)) -> list[ComputeBackend]:
    """The executors: the one ORCHESTRATION_BACKEND selects is active; planned ones are 'coming_soon'."""
    auth.require(principal, "admin")
    return [ComputeBackend.model_validate(b) for b in service.backends()]


@router.get("/machines", response_model=list[Machine], responses=_example(COMPUTE_MACHINES_EXAMPLE))
async def compute_machines(
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> list[Machine]:
    """Machines that run steps, with hardware, heartbeat state, current utilisation and whether they are registered."""
    found = await service.machines(get_orchestrator())
    if settings.ORCHESTRATION_BACKEND != "local":
        registered = await registrations.registered_machines()
        found = [{**m, "registered": m["id"] in registered} for m in found]
    return [Machine.model_validate(m) for m in found]


@router.get(
    "/utilization", response_model=list[MachineUtilizationSeries], responses=_example(COMPUTE_UTILIZATION_EXAMPLE)
)
async def compute_utilization(
    metric: Literal["gpu", "cpu", "memory", "vram"] = Query("gpu"),
    hours: int = Query(24, ge=1, le=MAX_HOURS),
    principal: Principal = Depends(auth.current_principal),
) -> list[MachineUtilizationSeries]:
    """Per-machine samples (one every 5 minutes, kept 62 days); machines without the metric are left out."""
    auth.require(principal, "admin")
    series = await get_sample_store().series(metric, hours)
    return [MachineUtilizationSeries.model_validate(s) for s in series]


@router.get("/queue", response_model=list[QueueEntry], responses=_example(COMPUTE_QUEUE_EXAMPLE))
async def compute_queue(principal: Principal = Depends(auth.current_principal)) -> list[QueueEntry]:
    """Steps of live runs in every project that are running, paused or waiting, with their memory reservation."""
    auth.require(principal, "admin")
    names = {p["id"]: p["name"] for p in await get_identity_store().projects_for(principal)}
    return [QueueEntry.model_validate(e) for e in service.queue(get_orchestrator(), names)]


@router.get("/costs", response_model=ComputeCostReport)
async def compute_costs(
    month: str | None = Query(None, description="YYYY-MM, default the current month (UTC)"),
    principal: Principal = Depends(_admin),
    run_store: RunStore = Depends(get_run_store),
    sample_store: SampleStore = Depends(get_samples),
) -> ComputeCostReport:
    """The month's GPU-hours and cost per project, against the budget (rate, currency and budget: settings)."""
    names = {p["id"]: p["name"] for p in await get_identity_store().projects_for(principal)}
    try:
        report = await cost_report(month or current_month(), run_store, sample_store, names)
    except CostMonthError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return ComputeCostReport.model_validate(report)


@router.post("/machines/registrations", response_model=MachineRegistration, status_code=status.HTTP_201_CREATED)
async def register_machine(
    request: Request,
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> MachineRegistration:
    """A one-time join token (valid one hour) inside the command a new machine runs to join the shared worker queue."""
    try:
        created = await create_registration(registrations, principal.user_id or principal.subject)
    except RegistrationUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    registration_id = created.pop("registration_id")
    annotate(request, resource_id=registration_id, resource_label=registration_id, summary="join token created")
    return MachineRegistration.model_validate(created)


@router.get("/machines/registrations", response_model=list[MachineRegistrationRecord])
async def list_machine_registrations(
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> list[MachineRegistrationRecord]:
    """Every join token, newest first: pending, expired, active (a machine joined with it) or revoked."""
    return [MachineRegistrationRecord.model_validate(r) for r in await registrations.registrations()]


@router.delete("/machines/registrations/{registration_id}", response_model=MachineRegistrationRecord)
async def revoke_machine_registration(
    registration_id: str,
    request: Request,
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> MachineRegistrationRecord:
    """Revoke a join token or the registration of the machine that used it: the token can no longer join, and with
    COMPUTE_REQUIRE_REGISTRATION the machine's results are refused from now on."""
    revoked = await registrations.revoke(registration_id)
    if revoked is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No machine registration {registration_id}")
    label = revoked["machine_id"] or registration_id
    annotate(request, resource_id=registration_id, resource_label=label, summary="machine registration revoked")
    return MachineRegistrationRecord.model_validate(revoked)


@router.get("/quotas", response_model=list[ProjectQuotaUsage])
async def compute_quotas(principal: Principal = Depends(_admin)) -> list[ProjectQuotaUsage]:
    """Every project's limits (platform defaults COMPUTE_QUOTA_* unless overridden), its running steps and the month's
    GPU-hours."""
    gate = get_quota_gate()
    month = await gate.month_usage()
    overrides = gate.store.all()
    rows = []
    for project in await get_identity_store().projects_for(principal):
        pid = project["id"]
        rows.append(
            ProjectQuotaUsage(
                project_id=pid,
                project_name=project["name"],
                effective=QuotaLimits.model_validate(gate.effective(pid).model_dump()),
                override=QuotaOverride.model_validate(overrides.get(pid, ProjectQuota()).model_dump()),
                gpu_hours_this_month=round(month.gpu_hours.get(pid, 0.0), 2),
                **gate.usage(pid),
            )
        )
    return rows


@router.put("/quotas/{project_id}", response_model=QuotaLimits)
async def set_compute_quota(
    project_id: str, body: QuotaOverride, request: Request, principal: Principal = Depends(_admin)
) -> QuotaLimits:
    """Set a project's limits; a field left null keeps the platform default. Applies to steps that start from now on."""
    known = {p["id"] for p in await get_identity_store().projects_for(principal)}
    if project_id not in known:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No project {project_id}")
    gate = get_quota_gate()
    gate.store.set(project_id, ProjectQuota.model_validate(body.model_dump()))
    annotate(request, resource_id=project_id, resource_label=project_id, summary="compute quota set")
    return QuotaLimits.model_validate(gate.effective(project_id).model_dump())


@router.delete("/quotas/{project_id}", response_model=QuotaLimits)
async def clear_compute_quota(
    project_id: str, request: Request, principal: Principal = Depends(_admin)
) -> QuotaLimits:
    """Remove a project's overrides: the platform defaults apply again."""
    gate = get_quota_gate()
    gate.store.clear(project_id)
    annotate(request, resource_id=project_id, resource_label=project_id, summary="compute quota cleared")
    return QuotaLimits.model_validate(gate.effective(project_id).model_dump())


@router.get("/cloud/targets", response_model=list[CloudComputeTargetInfo])
async def cloud_compute_targets(principal: Principal = Depends(_admin)) -> list[CloudComputeTargetInfo]:
    """Providers of GPU machines the platform can start workers on; planned ones are 'coming_soon'."""
    return [CloudComputeTargetInfo.model_validate(t) for t in cloud_registry.catalog()]


@router.get("/cloud/machines", response_model=list[CloudMachineInfo])
async def cloud_compute_machines(principal: Principal = Depends(_admin)) -> list[CloudMachineInfo]:
    """The GPU machines this platform provisioned, with their price per GPU-hour (it feeds the cost report)."""
    return [CloudMachineInfo.model_validate(m.model_dump()) for m in get_cloud_machine_store().all()]


@router.post("/cloud/machines", response_model=CloudMachineInfo, status_code=status.HTTP_201_CREATED)
async def provision_cloud_machine(
    body: CloudProvisionRequest,
    request: Request,
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> CloudMachineInfo:
    """Start a worker on a GPU machine with a one-time join token: it joins the shared queue as a registered machine."""
    spec = ProvisionSpec.model_validate(body.model_dump(exclude={"provider"}))
    try:
        machine = await provision_machine(body.provider, spec, registrations, principal.user_id or principal.subject)
    except (CloudComputeConfigError, RegistrationUnavailableError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except CloudComputeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    annotate(request, resource_id=machine.id, resource_label=machine.machine_id, summary="cloud GPU machine provisioned")
    return CloudMachineInfo.model_validate(machine.model_dump())


@router.delete("/cloud/machines/{machine_id}", response_model=CloudMachineInfo)
async def terminate_cloud_machine(
    machine_id: str, request: Request, principal: Principal = Depends(_admin)
) -> CloudMachineInfo:
    """Stop the worker of a provisioned machine; its price still applies to the steps it ran."""
    try:
        machine = await terminate_machine(machine_id)
    except CloudComputeConfigError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except CloudComputeError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    annotate(request, resource_id=machine.id, resource_label=machine.machine_id, summary="cloud GPU machine terminated")
    return CloudMachineInfo.model_validate(machine.model_dump())


@router.patch("/machines/{machine_id}", response_model=Machine)
async def edit_machine(
    machine_id: str,
    body: MachineEdit,
    request: Request,
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> Machine:
    """Change a machine's display name (shared workers only)."""
    try:
        await service.rename_machine(get_orchestrator(), machine_id, body.name)
    except service.MachineNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except service.MachineError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    annotate(request, resource_id=machine_id, resource_label=machine_id, summary="machine renamed")
    registered = await registrations.registered_machines()
    found = [{**m, "registered": m["id"] in registered} for m in await service.machines(get_orchestrator())]
    return Machine.model_validate(next(m for m in found if m["id"] == machine_id))


@router.delete("/machines/{machine_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_machine(
    machine_id: str,
    request: Request,
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
) -> None:
    """Remove a machine that stopped reporting, with its display name, and revoke its registration so it cannot join
    again with the same token. A machine that is online is refused (409)."""
    try:
        await service.remove_machine(get_orchestrator(), machine_id)
    except service.MachineNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except service.MachineError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    for record in await registrations.registrations():
        if record["machine_id"] == machine_id and record.get("state") != "revoked":
            await registrations.revoke(record["id"])
    annotate(request, resource_id=machine_id, resource_label=machine_id, summary="machine removed")
