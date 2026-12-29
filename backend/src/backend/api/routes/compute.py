"""The Compute screen (d21 "Compute"): executors, machines, utilisation history and the cross-project step queue.

Workspace-wide (``/compute/`` is not project-scoped) and for platform admins only: also the monthly cost report and
machine registration tokens (ISS-0083).
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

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
    ComputeNodeCreate,
    ComputeNodeUpdate,
    ComputeNodeView,
    ComputeRuntime,
    ComputeUnitAction,
    ComputeUnitSpec,
    DiscoveredNode,
    Machine,
    MachineDetail,
    MachineEdit,
    MachineRegistration,
    MachineRegistrationRecord,
    MachineStepPage,
    MachineUtilizationSeries,
    ProjectQuotaUsage,
    QueueEntry,
    QuotaLimits,
    QuotaOverride,
    ReachabilityResult,
    WorkerLogTail,
)
from backend.core.pipeline.compute import machine_detail, node_admin, service
from backend.core.pipeline.compute.cloud import registry as cloud_registry
from backend.core.pipeline.compute.cloud.base import CloudComputeConfigError, CloudComputeError, ProvisionSpec
from backend.core.pipeline.compute.cloud.provisioning import (
    get_cloud_machine_store,
    provision_machine,
    terminate_machine,
)
from backend.core.pipeline.compute.costs import CostMonthError, cost_report, current_month
from backend.core.pipeline.compute.log_tail import DEFAULT_TAIL_LINES, MAX_TAIL_LINES
from backend.core.pipeline.compute.node_store import NodeNotFoundError
from backend.core.pipeline.compute.nodes import ComputeUnit, GpuInfo, Node, PlanError
from backend.core.pipeline.compute.plan import PlanPublisher
from backend.core.pipeline.compute.reachability import check_artifact_store, check_redis, check_shared_data
from backend.core.pipeline.compute.registration import RegistrationUnavailableError, create_registration
from backend.core.pipeline.compute.registration_store import RegistrationStore
from backend.core.pipeline.compute.samples import SampleStore, get_sample_store
from backend.core.pipeline.engine.quotas import ProjectQuota, get_quota_gate
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.config import settings
from backend.core.platform.logging_config import redact_known
from backend.core.platform.storage.artifact_store import get_artifact_store
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal, get_identity_store
from backend.core.tenancy.secrets.redaction import redactor_for
from backend.dependencies.admin import get_machine_registrations, get_node_publisher, get_samples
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


async def _with_registration(
    found: list[dict[str, Any]], registrations: RegistrationStore, nodes: PlanPublisher
) -> list[dict[str, Any]]:
    """The machines with ``local`` and ``registered``. The server's own machine (its node was added as "This machine")
    needs no join token, so it is unregistered only when every machine must register (ISS-0676)."""
    registered = await registrations.registered_machines()
    local = {node.id for node in await nodes.store.nodes() if node.kind == "local"}
    exempt = set() if settings.COMPUTE_REQUIRE_REGISTRATION else local - registered
    return [
        {**m, "local": m["id"] in local, "registered": None if m["id"] in exempt else m["id"] in registered}
        for m in found
    ]


@router.get("/machines", response_model=list[Machine], responses=_example(COMPUTE_MACHINES_EXAMPLE))
async def compute_machines(
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> list[Machine]:
    """Machines that run steps, with hardware, heartbeat state, current utilisation and whether they are registered."""
    found = await service.machines(get_orchestrator())
    if settings.ORCHESTRATION_BACKEND != "local":
        found = await _with_registration(found, registrations, nodes)
    return [Machine.model_validate(m) for m in found]


@router.get(
    "/utilization", response_model=list[MachineUtilizationSeries], responses=_example(COMPUTE_UTILIZATION_EXAMPLE)
)
async def compute_utilization(
    metric: Literal["gpu", "cpu", "memory", "vram"] = Query("gpu"),
    hours: int = Query(24, ge=1, le=MAX_HOURS),
    machine_id: str | None = Query(None, description="Only this machine's series (the machine page, D28)"),
    principal: Principal = Depends(auth.current_principal),
) -> list[MachineUtilizationSeries]:
    """Per-machine samples (one every 5 minutes, kept 62 days); machines without the metric are left out."""
    auth.require(principal, "admin")
    series = await get_sample_store().series(metric, hours, machine_id)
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


@router.post("/machines/reachability", response_model=list[ReachabilityResult])
async def check_reachability(
    nodes: PlanPublisher = Depends(get_node_publisher), principal: Principal = Depends(_admin)
) -> list[ReachabilityResult]:
    """What the platform reaches (D23 §6.5): Redis (shared workers only) and whether its address is public, a write
    and read on the artifact store, and whether nodes on other machines can get step outputs. Each node's agent runs
    the same Redis and store checks from its own machine; the node view shows them."""
    checks = await check_redis(settings.REDIS_URL) if settings.ORCHESTRATION_BACKEND == "shared_memory" else []
    scratch = Path(settings.RUNTIME_PATH) / "temp"
    checks.append(await asyncio.to_thread(check_artifact_store, get_artifact_store(), scratch))
    remote = [node.id for node in await nodes.store.nodes() if node.kind != "local"]
    checks.append(check_shared_data(settings.ARTIFACT_STORE, remote))
    return [ReachabilityResult.model_validate(check.model_dump()) for check in checks]


async def _project_names(principal: Principal) -> dict[str, str]:
    return {p["id"]: p["name"] for p in await get_identity_store().projects_for(principal)}


def _member_projects(principal: Principal, names: dict[str, str]) -> list[str] | None:
    """None for a platform admin (the whole machine); otherwise the caller's projects, whose steps alone they see."""
    return None if principal.can("admin") else list(names)


# Registered after the literal /machines/registrations and /machines/reachability paths, so those match first.
@router.get("/machines/{machine_id}", response_model=MachineDetail, responses=_example(MachineDetail.EXAMPLE))
async def get_machine(
    machine_id: str,
    principal: Principal = Depends(auth.current_principal),
    registrations: RegistrationStore = Depends(get_machine_registrations),
    nodes: PlanPublisher = Depends(get_node_publisher),
    run_store: RunStore = Depends(get_run_store),
) -> MachineDetail:
    """One machine (D28): its row of the Machines table, its node, workers, the live steps on it, its agent's
    reachability checks and how many steps ended here in the last 24 h. 404 when nothing names the id.

    Anyone signed in may ask: a project member gets a read-only view limited to their projects' steps, and 404 for a
    machine none of their steps runs or ran on (D28 §7)."""
    publisher = nodes if settings.ORCHESTRATION_BACKEND == "shared_memory" else None
    names = await _project_names(principal)
    projects = _member_projects(principal, names)
    try:
        found = await machine_detail.detail(
            get_orchestrator(), publisher, run_store, machine_id, names, projects=projects
        )
    except service.MachineNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if found["machine"] is not None and projects is None and settings.ORCHESTRATION_BACKEND != "local":
        found["machine"] = (await _with_registration([found["machine"]], registrations, nodes))[0]
    return MachineDetail.model_validate(found)


@router.get("/machines/{machine_id}/steps", response_model=MachineStepPage)
async def get_machine_steps(
    machine_id: str,
    step_status: str = Query("all", alias="status", description="all, completed, failed or cancelled"),
    since: datetime | None = Query(None, description="Steps that ended at or after this time"),
    until: datetime | None = Query(None, description="Steps that ended before this time"),
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = Query(None, description="next_cursor of the previous page"),
    principal: Principal = Depends(auth.current_principal),
    run_store: RunStore = Depends(get_run_store),
) -> MachineStepPage:
    """Finished steps that ran on the machine, the last to end first, a page at a time (D28 §4.2). A project member
    sees only their projects' steps."""
    names = await _project_names(principal)
    try:
        page = await machine_detail.history(
            run_store, machine_id, names, step_status, since, until, limit, cursor, _member_projects(principal, names)
        )
    except machine_detail.MachineHistoryError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return MachineStepPage.model_validate(page)


@router.get(
    "/machines/{machine_id}/workers/{unit}/log",
    response_model=WorkerLogTail,
    responses=_example(WorkerLogTail.EXAMPLE),
)
async def get_worker_log(
    machine_id: str,
    unit: str,
    request: Request,
    lines: int = Query(DEFAULT_TAIL_LINES, ge=1, le=MAX_TAIL_LINES),
    principal: Principal = Depends(_admin),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> WorkerLogTail:
    """The last lines of a worker's log, at most 64 KB, read on demand by the machine's node agent (D28 phase 3; the
    API's own log in local mode). Redacted with every project's secrets; audited as ``machine_log_viewed``. 409 when
    nothing on the machine can read it, 504 when its agent does not answer within 10 s."""
    annotate(request, resource_id=machine_id, resource_label=f"{machine_id}/{unit}", summary="worker log viewed")
    redactors = [await redactor_for(p["id"]) for p in await get_identity_store().projects_for(principal)]

    def redact(text: str) -> str:
        for hide in redactors:
            text = hide(text)
        return redact_known(text)

    publisher = nodes if settings.ORCHESTRATION_BACKEND == "shared_memory" else None
    try:
        found = await machine_detail.worker_log(publisher, machine_id, unit, lines, redact)
    except service.MachineNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except machine_detail.WorkerLogUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except machine_detail.WorkerLogTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    return WorkerLogTail.model_validate(found)


@router.patch("/machines/{machine_id}", response_model=Machine)
async def edit_machine(
    machine_id: str,
    body: MachineEdit,
    request: Request,
    principal: Principal = Depends(_admin),
    registrations: RegistrationStore = Depends(get_machine_registrations),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> Machine:
    """Change a machine's display name (shared workers only)."""
    try:
        await service.rename_machine(get_orchestrator(), machine_id, body.name)
    except service.MachineNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except service.MachineError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    annotate(request, resource_id=machine_id, resource_label=machine_id, summary="machine renamed")
    found = await _with_registration(await service.machines(get_orchestrator()), registrations, nodes)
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


# -- compute nodes and their worker plans (D23 §12.1) ------------------------------------------------------------


def _units(node_id: str, specs: list[ComputeUnitSpec]) -> list[ComputeUnit]:
    try:
        return [ComputeUnit.make(node_id, spec.name, **spec.model_dump(exclude={"name"})) for spec in specs]
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


def _plan_refused(exc: PlanError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"message": str(exc), "problems": exc.problems}
    )


def _worker_store() -> object:
    return getattr(getattr(get_orchestrator(), "node_dispatcher", None), "store", None)


async def _view(node_id: str, nodes: PlanPublisher) -> ComputeNodeView:
    try:
        return ComputeNodeView.model_validate(await node_admin.one_view(node_id, nodes, _worker_store()))
    except NodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/runtimes", response_model=list[ComputeRuntime])
async def compute_runtimes(principal: Principal = Depends(_admin)) -> list[ComputeRuntime]:
    """How a node can start its units; the ones not built yet are listed with the reason."""
    return [ComputeRuntime.model_validate(r) for r in node_admin.runtimes()]


@router.get("/nodes", response_model=list[ComputeNodeView])
async def list_compute_nodes(
    principal: Principal = Depends(_admin), nodes: PlanPublisher = Depends(get_node_publisher)
) -> list[ComputeNodeView]:
    """Every node with its plan, and the state of each unit as its agent reports it."""
    views = await node_admin.node_views(nodes.store, nodes.channel, _worker_store())
    return [ComputeNodeView.model_validate(v) for v in views]


@router.get("/nodes/discovered", response_model=list[DiscoveredNode])
async def discovered_compute_nodes(
    principal: Principal = Depends(_admin), nodes: PlanPublisher = Depends(get_node_publisher)
) -> list[DiscoveredNode]:
    """Machines whose node agent reports but that are not added as nodes yet (registration command, SSH)."""
    return [DiscoveredNode.model_validate(d) for d in await node_admin.discovered(nodes.store, nodes.channel)]


@router.get("/nodes/{node_id}", response_model=ComputeNodeView)
async def get_compute_node(
    node_id: str, principal: Principal = Depends(_admin), nodes: PlanPublisher = Depends(get_node_publisher)
) -> ComputeNodeView:
    return await _view(node_id, nodes)


@router.post("/nodes", response_model=ComputeNodeView, status_code=status.HTTP_201_CREATED)
async def add_compute_node(
    body: ComputeNodeCreate,
    request: Request,
    principal: Principal = Depends(_admin),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> ComputeNodeView:
    """Add a node with its plan (the auto layout when ``units`` is null) and publish the plan to its agent. A ``local``
    node is this machine: the API starts its agent. Other machines start theirs with the registration command."""
    try:
        node_admin.require_shared_workers()
    except node_admin.NodesUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if body.id is None and body.kind != "local":
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Give the node's machine id")
    if body.id is None:
        from backend.core.pipeline.compute.hardware import machine_id

        body = body.model_copy(update={"id": machine_id()})
    if await nodes.store.get(str(body.id)) is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Compute node {body.id} already exists")
    gpus = [GpuInfo.model_validate(g.model_dump()) for g in body.gpus or []]
    if body.kind == "local" and body.gpus is None:
        gpus = await _local_gpus()
    node = Node.model_validate({**body.model_dump(exclude={"units", "gpus"}), "gpus": [g.model_dump() for g in gpus]})
    units = _units(node.id, body.units) if body.units is not None else None
    try:
        await nodes.save_node(node, units)
    except PlanError as exc:
        raise _plan_refused(exc) from exc
    if node.kind == "local":
        try:
            node_admin.start_local_agent(node.id)
        except node_admin.NodesUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    annotate(request, resource_id=node.id, resource_label=node.name or node.id, summary="compute node added")
    return await _view(node.id, nodes)


async def _local_gpus() -> list[GpuInfo]:
    import asyncio

    from backend.core.pipeline.compute.agent.agent import detect_gpus

    return await asyncio.to_thread(detect_gpus)


@router.patch("/nodes/{node_id}", response_model=ComputeNodeView)
async def edit_compute_node(
    node_id: str,
    body: ComputeNodeUpdate,
    request: Request,
    principal: Principal = Depends(_admin),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> ComputeNodeView:
    """Rename a node, change its runtime or allow GPU sharing (its plan must still be valid)."""
    try:
        await node_admin.update_node(nodes, node_id, body.model_dump(exclude_none=True))
    except NodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PlanError as exc:
        raise _plan_refused(exc) from exc
    annotate(request, resource_id=node_id, resource_label=node_id, summary="compute node edited")
    return await _view(node_id, nodes)


@router.put("/nodes/{node_id}/units", response_model=ComputeNodeView)
async def set_compute_units(
    node_id: str,
    body: list[ComputeUnitSpec],
    request: Request,
    principal: Principal = Depends(_admin),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> ComputeNodeView:
    """Replace the node's plan (the Workers editor). Refused (422, with every problem) when units share a GPU without
    GPU sharing, fractions on a GPU add up to more than 1, or a unit names a GPU the node does not have. The agent
    applies it within seconds: new units start, removed or changed ones drain first."""
    try:
        await nodes.set_units(node_id, _units(node_id, body))
    except NodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PlanError as exc:
        raise _plan_refused(exc) from exc
    annotate(request, resource_id=node_id, resource_label=node_id, summary=f"worker plan set ({len(body)} units)")
    return await _view(node_id, nodes)


@router.post("/nodes/{node_id}/units/{name}/actions", response_model=ComputeNodeView)
async def compute_unit_action(
    node_id: str,
    name: str,
    body: ComputeUnitAction,
    request: Request,
    principal: Principal = Depends(_admin),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> ComputeNodeView:
    """Restart a unit, stop it now (its step is queued again), drain it (finish the step, then stop) or start it."""
    try:
        await node_admin.unit_action(nodes, node_id, name, body.action)
    except NodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    annotate(request, resource_id=f"{node_id}/{name}", resource_label=f"{node_id}/{name}", summary=body.action)
    return await _view(node_id, nodes)


@router.delete("/nodes/{node_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_compute_node(
    node_id: str,
    request: Request,
    principal: Principal = Depends(_admin),
    nodes: PlanPublisher = Depends(get_node_publisher),
) -> None:
    """Remove a node: its plan is withdrawn, so its agent drains every unit (running steps finish first)."""
    if not await nodes.remove(node_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No compute node {node_id!r}")
    annotate(request, resource_id=node_id, resource_label=node_id, summary="compute node removed")
