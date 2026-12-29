"""Request and response models of the compute routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


class ComputeBackend(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ray",
        "label": "Ray cluster",
        "description": "Run steps on a Ray cluster.",
        "state": "coming_soon",
    }
    id: str = Field(description="e.g. local, shared_memory, ray")
    label: str
    description: str
    state: Literal["active", "available", "unavailable", "coming_soon"]


class GpuSpec(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "NVIDIA GeForce RTX 4090", "memory_gb": 24.0}
    name: str
    memory_gb: float


class Machine(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "lab-server-2",
        "name": "lab-server-2",
        "status": "online",
        "last_heartbeat_at": "2026-12-18T11:42:05Z",
        "hardware": {
            "cpu_count": 64,
            "memory_gb": 512.0,
            "gpus": [
                {"name": "NVIDIA A100 80GB", "memory_gb": 80.0},
                {"name": "NVIDIA A100 80GB", "memory_gb": 80.0},
                {"name": "NVIDIA A100 80GB", "memory_gb": 80.0},
                {"name": "NVIDIA A100 80GB", "memory_gb": 80.0},
            ],
        },
        "usage": {"cpu_percent": 31.0, "memory_percent": 44.0, "gpu_percent": 63.0, "vram_percent": 55.0},
        "worker_count": 2,
        "active_steps": 1,
    }
    id: str = Field(description="machine_id (hostname by default)")
    name: str
    status: Literal["online", "lost"]
    last_heartbeat_at: datetime
    hardware: MachineHardware
    usage: MachineUsage | None = Field(None, description="None when lost")
    worker_count: int = Field(description="workers on this machine (1 in local mode)")
    active_steps: int
    registered: bool | None = Field(
        None,
        description="joined with a registration token that is not revoked; None when it needs none: in local mode, and "
        "for the server's own machine unless every machine must register",
    )
    local: bool = Field(False, description="the server's own machine, added as This machine (shared workers only)")
    editable: bool = Field(False, description="its display name can be changed (shared workers only)")
    removable: bool = Field(False, description="it stopped reporting and can be removed")


class MachineEdit(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "lab server 2"}
    name: str | None = Field(None, description="display name; empty or null goes back to the machine_id")


class MachineHardware(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "cpu_count": 16,
        "memory_gb": 64.0,
        "gpus": [{"name": "NVIDIA GeForce RTX 4090", "memory_gb": 24.0}],
    }
    cpu_count: int | None = Field(None, description="None if the lost machine never reported it")
    memory_gb: float | None = Field(None)
    gpus: list[GpuSpec]


class MachineUsage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "cpu_percent": 12.0,
        "memory_percent": 36.0,
        "gpu_percent": None,
        "vram_percent": None,
    }
    cpu_percent: float
    memory_percent: float
    gpu_percent: float | None = Field(None, description="None = no GPU")
    vram_percent: float | None = Field(None)


class MachineUtilizationSeries(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "machine_id": "workstation",
        "name": "workstation",
        "metric": "gpu",
        "points": [{"t": "2026-12-17T12:00:00Z", "value": 10.0}, {"t": "2026-12-17T12:05:00Z", "value": 8.0}],
    }
    machine_id: str
    name: str
    metric: Literal["gpu", "cpu", "memory", "vram"]
    points: list[UtilizationPoint]


class QueueEntry(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "job_id": "5b0e6a52-7d6c-4c1e-9a43-0d7e2b8f1a10",
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000012",
        "node_id": "training_1",
        "label": "Run #12 · training",
        "job_type": "training",
        "project_id": "p_1a2b3c4d5e6f",
        "project_name": "Vision experiments",
        "state": "running",
        "machine_id": "workstation",
        "reserved_memory_gb": 18.0,
        "queued_at": "2026-12-18T09:10:00Z",
        "pool": "gpu",
        "unit_id": "workstation/gpu0",
        "waiting_reason": None,
    }
    job_id: str
    execution_id: str
    node_id: str
    label: str = Field(description="e.g. 'Run #12 · training'")
    job_type: str = Field(description="JobType value")
    project_id: str
    project_name: str
    state: Literal["running", "waiting_for_memory", "queued", "paused"]
    machine_id: str | None = Field(None, description="None until placed")
    reserved_memory_gb: float
    queued_at: datetime
    started_at: datetime | None = Field(None, description="When the step started running")
    pool: str | None = Field(None, description="The compute pool the step goes to (D23 §8.2): gpu, cpu or deploy")
    unit_id: str | None = Field(None, description="The compute unit it was placed on (D23), when placed")
    placed_units: list[str] = Field(
        default_factory=list, description="Every unit of a multi-node step, rank 0 first (D23 §8.4); empty otherwise"
    )
    waiting_reason: str | None = Field(None, description="Why it waits for a unit, while it does")


class UtilizationPoint(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"t": "2026-12-18T11:40:00Z", "value": 87.0}
    t: datetime
    value: float = Field(description="percent")


class ProjectCost(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "project_id": "p_1a2b3c4d5e6f",
        "project_name": "Churn tabular",
        "amount": 96.0,
        "gpu_hours": 40.2,
    }
    project_id: str
    project_name: str
    amount: float
    gpu_hours: float


class ComputeCostReport(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "month": "2026-12",
        "currency": "USD",
        "total": 412.0,
        "budget": 600.0,
        "budget_state": "ok",
        "budget_used_percent": 68.7,
        "metered_gpu_hours": 180.1,
        "estimated_gpu_hours": 0.0,
        "basis": "GPU hours × machine rate; local machines at electricity cost.",
        "by_project": [
            {"project_id": "p_1a2b3c4d5e6f", "project_name": "Vision experiments", "amount": 214.0, "gpu_hours": 96.5},
            {"project_id": "p_2b3c4d5e6f70", "project_name": "Churn tabular", "amount": 96.0, "gpu_hours": 40.2},
            {"project_id": "p_9e8d7c6b5a40", "project_name": "Tiny GPT course", "amount": 71.0, "gpu_hours": 31.0},
            {"project_id": "p_3c4d5e6f7081", "project_name": "Sensor forecasting", "amount": 31.0, "gpu_hours": 12.4},
        ],
    }
    month: str = Field(description="YYYY-MM")
    currency: str = Field(description="ISO 4217")
    total: float
    budget: float | None = Field(None)
    budget_state: Literal["none", "ok", "warning", "exceeded"] = Field(
        "none", description="none = no budget; warning from 80% of it"
    )
    budget_used_percent: float | None = Field(None, description="total as a percent of the budget")
    metered_gpu_hours: float = Field(0.0, description="from steps that recorded the machine and GPUs they ran on")
    estimated_gpu_hours: float = Field(0.0, description="from steps recorded before metering (one GPU while one was seen)")
    basis: str = Field(description="how cost is computed, shown under the chart")
    by_project: list[ProjectCost]


class MachineRegistration(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "command": "REDIS_URL=redis://***@10.0.4.2:6379/0 MW_JOIN_TOKEN=mwj_9c… python -m backend.core.pipeline.engine.orchestration.runner node-agent",
        "install_command": "python3 -m venv mw-worker && . mw-worker/bin/activate && pip install 'backend[cu] @ https://files.example.com/backend-0.1.0-py3-none-any.whl'",
        "token_expires_at": "2026-12-18T12:42:00Z",
        "instructions": "Run this on the new machine from a checkout with the backend installed.",
    }
    command: str = Field(description="shell command to run on the new machine")
    install_command: str = Field(
        default="", description="installs the worker package first (empty: COMPUTE_WORKER_PACKAGE is not set)"
    )
    token_expires_at: datetime
    instructions: str


class MachineRegistrationRecord(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "mr_3f9a1c0b7d2e4a51",
        "machine_id": "lab-server-2",
        "state": "active",
        "created_by_id": "u_admin",
        "created_at": "2026-12-18T11:42:00Z",
        "expires_at": "2026-12-18T12:42:00Z",
        "used_at": "2026-12-18T11:50:12Z",
        "revoked_at": None,
    }
    id: str
    machine_id: str | None = Field(None, description="the machine that redeemed the token; None until then")
    state: Literal["pending", "expired", "active", "revoked"]
    created_by_id: str
    created_at: datetime
    expires_at: datetime
    used_at: datetime | None = Field(None)
    revoked_at: datetime | None = Field(None)


COMPUTE_MACHINES_EXAMPLE: list[dict[str, Any]] = [
    {
        "id": "workstation",
        "name": "workstation",
        "status": "online",
        "last_heartbeat_at": "2026-12-18T11:42:05+05:30",
        "hardware": {"cpu_count": 16, "memory_gb": 64.0, "gpus": [{"name": "RTX 4090", "memory_gb": 24.0}]},
        "usage": {"cpu_percent": 42.0, "memory_percent": 58.0, "gpu_percent": 87.0, "vram_percent": 71.0},
        "worker_count": 1,
        "active_steps": 1,
    },
    {
        "id": "lab-server-2",
        "name": "lab-server-2",
        "status": "online",
        "last_heartbeat_at": "2026-12-18T11:42:05+05:30",
        "hardware": {
            "cpu_count": 64,
            "memory_gb": 512.0,
            "gpus": [
                {"name": "A100", "memory_gb": 80.0},
                {"name": "A100", "memory_gb": 80.0},
                {"name": "A100", "memory_gb": 80.0},
                {"name": "A100", "memory_gb": 80.0},
            ],
        },
        "usage": {"cpu_percent": 31.0, "memory_percent": 44.0, "gpu_percent": 63.0, "vram_percent": 55.0},
        "worker_count": 2,
        "active_steps": 1,
    },
    {
        "id": "laptop",
        "name": "laptop",
        "status": "online",
        "last_heartbeat_at": "2026-12-18T11:42:05+05:30",
        "hardware": {"cpu_count": 8, "memory_gb": 16.0, "gpus": []},
        "usage": {"cpu_percent": 12.0, "memory_percent": 36.0, "gpu_percent": None, "vram_percent": None},
        "worker_count": 1,
        "active_steps": 0,
    },
    {
        "id": "lab-server-3",
        "name": "lab-server-3",
        "status": "lost",
        "last_heartbeat_at": "2026-12-18T11:36:00+05:30",
        "hardware": {
            "cpu_count": None,
            "memory_gb": None,
            "gpus": [{"name": "A100", "memory_gb": 40.0}, {"name": "A100", "memory_gb": 40.0}],
        },
        "usage": None,
        "worker_count": 0,
        "active_steps": 0,
    },
]


COMPUTE_UTILIZATION_EXAMPLE: list[dict[str, Any]] = [
    {
        "machine_id": "workstation",
        "name": "workstation",
        "metric": "gpu",
        "points": [
            {"t": "2026-12-17T00:00:00+05:30", "value": 10.0},
            {"t": "2026-12-17T01:00:00+05:30", "value": 8.0},
            {"t": "2026-12-17T02:00:00+05:30", "value": 6.0},
            {"t": "2026-12-17T03:00:00+05:30", "value": 5.0},
            {"t": "2026-12-17T04:00:00+05:30", "value": 5.0},
            {"t": "2026-12-17T05:00:00+05:30", "value": 6.0},
            {"t": "2026-12-17T06:00:00+05:30", "value": 30.0},
            {"t": "2026-12-17T07:00:00+05:30", "value": 72.0},
            {"t": "2026-12-17T08:00:00+05:30", "value": 88.0},
            {"t": "2026-12-17T09:00:00+05:30", "value": 91.0},
            {"t": "2026-12-17T10:00:00+05:30", "value": 85.0},
            {"t": "2026-12-17T11:00:00+05:30", "value": 80.0},
            {"t": "2026-12-17T12:00:00+05:30", "value": 86.0},
            {"t": "2026-12-17T13:00:00+05:30", "value": 90.0},
            {"t": "2026-12-17T14:00:00+05:30", "value": 92.0},
            {"t": "2026-12-17T15:00:00+05:30", "value": 88.0},
            {"t": "2026-12-17T16:00:00+05:30", "value": 70.0},
            {"t": "2026-12-17T17:00:00+05:30", "value": 40.0},
            {"t": "2026-12-17T18:00:00+05:30", "value": 35.0},
            {"t": "2026-12-17T19:00:00+05:30", "value": 60.0},
            {"t": "2026-12-17T20:00:00+05:30", "value": 82.0},
            {"t": "2026-12-17T21:00:00+05:30", "value": 87.0},
            {"t": "2026-12-17T22:00:00+05:30", "value": 85.0},
            {"t": "2026-12-17T23:00:00+05:30", "value": 87.0},
        ],
    },
    {
        "machine_id": "lab-server-2",
        "name": "lab-server-2",
        "metric": "gpu",
        "points": [
            {"t": "2026-12-17T00:00:00+05:30", "value": 55.0},
            {"t": "2026-12-17T01:00:00+05:30", "value": 60.0},
            {"t": "2026-12-17T02:00:00+05:30", "value": 62.0},
            {"t": "2026-12-17T03:00:00+05:30", "value": 58.0},
            {"t": "2026-12-17T04:00:00+05:30", "value": 57.0},
            {"t": "2026-12-17T05:00:00+05:30", "value": 60.0},
            {"t": "2026-12-17T06:00:00+05:30", "value": 63.0},
            {"t": "2026-12-17T07:00:00+05:30", "value": 64.0},
            {"t": "2026-12-17T08:00:00+05:30", "value": 60.0},
            {"t": "2026-12-17T09:00:00+05:30", "value": 58.0},
            {"t": "2026-12-17T10:00:00+05:30", "value": 55.0},
            {"t": "2026-12-17T11:00:00+05:30", "value": 50.0},
            {"t": "2026-12-17T12:00:00+05:30", "value": 48.0},
            {"t": "2026-12-17T13:00:00+05:30", "value": 52.0},
            {"t": "2026-12-17T14:00:00+05:30", "value": 60.0},
            {"t": "2026-12-17T15:00:00+05:30", "value": 66.0},
            {"t": "2026-12-17T16:00:00+05:30", "value": 70.0},
            {"t": "2026-12-17T17:00:00+05:30", "value": 68.0},
            {"t": "2026-12-17T18:00:00+05:30", "value": 65.0},
            {"t": "2026-12-17T19:00:00+05:30", "value": 63.0},
            {"t": "2026-12-17T20:00:00+05:30", "value": 60.0},
            {"t": "2026-12-17T21:00:00+05:30", "value": 62.0},
            {"t": "2026-12-17T22:00:00+05:30", "value": 64.0},
            {"t": "2026-12-17T23:00:00+05:30", "value": 63.0},
        ],
    },
]


COMPUTE_QUEUE_EXAMPLE: list[dict[str, Any]] = [
    QueueEntry.EXAMPLE,
    {
        **QueueEntry.EXAMPLE,
        "job_id": "5b0e6a52-7d6c-4c1e-9a43-0d7e2b8f1a11",
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000412",
        "node_id": "batch_inference_1",
        "label": "batch-0412 · inference",
        "job_type": "batch_inference",
        "machine_id": "lab-server-2",
        "reserved_memory_gb": 6.0,
    },
    {
        **QueueEntry.EXAMPLE,
        "job_id": "5b0e6a52-7d6c-4c1e-9a43-0d7e2b8f1a12",
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000519",
        "node_id": "training_1",
        "label": "Sweep trial 19",
        "state": "waiting_for_memory",
        "machine_id": None,
        "reserved_memory_gb": 20.0,
    },
    {
        **QueueEntry.EXAMPLE,
        "job_id": "5b0e6a52-7d6c-4c1e-9a43-0d7e2b8f1a13",
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000604",
        "node_id": "evaluation_1",
        "label": "Run #4 · evaluation",
        "job_type": "evaluation",
        "project_id": "p_2b3c4d5e6f70",
        "project_name": "Churn tabular",
        "state": "queued",
        "machine_id": None,
        "reserved_memory_gb": 2.0,
    },
]


class QuotaLimits(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"max_concurrent_steps": 4, "gpu_hours_per_month": 200.0, "memory_gb": 64.0}
    max_concurrent_steps: int = Field(ge=0, description="0 = unlimited")
    gpu_hours_per_month: float = Field(ge=0, description="0 = unlimited")
    memory_gb: float = Field(ge=0, description="Reserved memory across the project's running steps; 0 = unlimited")


class QuotaOverride(Contract):
    """What an admin sets for a project; a field left out (null) keeps the platform default."""

    EXAMPLE: ClassVar[dict[str, Any]] = {"max_concurrent_steps": 2, "gpu_hours_per_month": None, "memory_gb": None}
    max_concurrent_steps: int | None = Field(default=None, ge=0, le=10_000)
    gpu_hours_per_month: float | None = Field(default=None, ge=0)
    memory_gb: float | None = Field(default=None, ge=0)


class ProjectQuotaUsage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "project_id": "p_2b3c4d5e6f70",
        "project_name": "Churn tabular",
        "effective": QuotaLimits.EXAMPLE,
        "override": QuotaOverride.EXAMPLE,
        "running_steps": 1,
        "reserved_memory_gb": 8.0,
        "gpu_hours_this_month": 41.5,
    }
    project_id: str
    project_name: str
    effective: QuotaLimits
    override: QuotaOverride
    running_steps: int
    reserved_memory_gb: float
    gpu_hours_this_month: float


class CloudComputeTargetInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ssh",
        "label": "GPU machine over SSH",
        "state": "available",
        "reason": "",
        "required_settings": ["COMPUTE_CLOUD_SSH_KEY_PATH"],
        "fields": [{"key": "host", "label": "Host", "required": True, "placeholder": "203.0.113.20"}],
    }
    id: str
    label: str
    state: Literal["available", "unavailable", "coming_soon"]
    reason: str
    required_settings: list[str]
    fields: list[dict[str, Any]] = Field(
        default_factory=list, description="The request fields this target asks for (key, label, required, ...)"
    )


class CloudProvisionRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "provider": "ssh",
        "host": "203.0.113.20",
        "user": "",
        "gpu_count": 1,
        "gpu_hour_rate": 1.2,
        "label": "A10 spot",
    }
    provider: str
    host: str = Field("", description="ssh: the machine's address")
    instance_type: str = Field("", max_length=120, description="lambda: instance type; runpod: GPU type")
    region: str = Field("", max_length=80, description="lambda: region; runpod: data center id (optional)")
    user: str = ""
    gpu_count: int = Field(default=1, ge=1, le=64)
    gpu_hour_rate: float = Field(default=0.0, ge=0)
    label: str = Field(default="", max_length=80)


class CloudMachineInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "cm_1a2b3c4d5e6f",
        "provider": "ssh",
        "host": "203.0.113.20",
        "machine_id": "gpu-box-1",
        "gpu_count": 1,
        "gpu_hour_rate": 1.2,
        "label": "A10 spot",
        "status": "running",
        "created_at": "2026-12-18T11:42:05Z",
    }
    id: str
    provider: str
    host: str
    machine_id: str
    gpu_count: int
    gpu_hour_rate: float
    label: str
    status: str
    created_at: datetime


# -- compute nodes and units (D23 §4, §12.1) ------------------------------------------------------------------------

_UNIT_EXAMPLE: dict[str, Any] = {
    "name": "gpu0",
    "gpus": [0],
    "gpu_memory_fraction": None,
    "cpu_cores": 8,
    "memory_gb": 32.0,
    "pools": ["gpu"],
    "runtime": None,
    "rate": 1.2,
    "desired": "running",
    "project_ids": [],
    "environment": "base",
}


class ComputeUnitSpec(Contract):
    """One unit of a node's plan, as the Workers editor sends it (its id is ``<node>/<name>``)."""

    EXAMPLE: ClassVar[dict[str, Any]] = _UNIT_EXAMPLE
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
    gpus: list[int] = Field(default_factory=list, description="GPU indices on the node; empty = a CPU unit")
    gpu_memory_fraction: float | None = Field(None, gt=0, le=1, description="For a GPU shared with other units")
    cpu_cores: float | None = Field(None, gt=0, description="Advisory with the process runtime")
    memory_gb: float | None = Field(None, gt=0, description="Advisory with the process runtime; used for matching")
    pools: list[str] = Field(default_factory=list, description="gpu, cpu, deploy; empty = gpu for a GPU unit, else cpu")
    runtime: Literal["auto", "process", "docker", "kubernetes"] | None = Field(None, description="None = the node's")
    rate: float | None = Field(None, ge=0, description="Price per hour")
    desired: Literal["running", "stopped"] = "running"
    project_ids: list[str] = Field(
        default_factory=list, description="Only these projects' steps run on it (D23 §8.6); empty = any project"
    )
    environment: str = Field(
        "base", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$", description="Engine environment it runs (D23 §10.3)"
    )


class ComputeUnitView(ComputeUnitSpec):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        **_UNIT_EXAMPLE,
        "id": "lab-box-1/gpu0",
        "state": "running",
        "pid": 41233,
        "restarts": 0,
        "last_exit_code": None,
        "message": "",
        "active_steps": 1,
    }
    id: str
    state: str = Field(description="running, draining, backoff, crash_loop, stopped, failed, or unknown (no agent)")
    pid: int | None = None
    restarts: int = 0
    last_exit_code: int | None = None
    message: str = ""
    active_steps: int = Field(0, description="Steps its worker runs now (from its heartbeat)")


class ComputeGpu(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"index": 0, "name": "NVIDIA A100 80GB", "memory_gb": 80.0}
    index: int = Field(ge=0)
    name: str = ""
    memory_gb: float | None = None


class ComputeNodeCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "lab-box-1",
        "name": "Lab box 1",
        "kind": "registered",
        "runtime": "auto",
        "allow_gpu_sharing": False,
        "units": None,
    }
    id: str | None = Field(
        None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$",
        description="The machine id its workers report; for kind local, null = this machine's",
    )
    name: str = Field("", max_length=120)
    kind: Literal["local", "registered", "ssh", "cloud", "kubernetes"] = "registered"
    host: str | None = Field(None, max_length=255)
    user: str | None = Field(None, max_length=64)
    runtime: Literal["auto", "process", "docker", "kubernetes"] = "auto"
    allow_gpu_sharing: bool = False
    gpus: list[ComputeGpu] | None = Field(None, description="Known GPUs; None = read from the machine when it reports")
    units: list[ComputeUnitSpec] | None = Field(None, description="The plan; None = the auto layout")


class ComputeNodeUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "Lab box 1", "allow_gpu_sharing": True}
    name: str | None = Field(None, max_length=120)
    runtime: Literal["auto", "process", "docker", "kubernetes"] | None = None
    allow_gpu_sharing: bool | None = None


class ReachabilityResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "redis", "ok": True, "detail": "Redis answers", "warning": False}
    name: Literal["redis", "redis_exposure", "artifact_store", "shared_data"]
    ok: bool
    detail: str
    warning: bool = Field(False, description="Steps may still run, but the setup is unsafe or fragile")


class ComputeNodeView(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "lab-box-1",
        "name": "Lab box 1",
        "kind": "registered",
        "host": None,
        "user": None,
        "runtime": "auto",
        "runtime_resolved": "process",
        "allow_gpu_sharing": False,
        "status": "online",
        "gpus": [ComputeGpu.EXAMPLE],
        "plan_version": 3,
        "applied_version": 3,
        "agent_seen_at": "2026-12-21T10:00:00Z",
        "checks": [ReachabilityResult.EXAMPLE],
        "units": [ComputeUnitView.EXAMPLE],
    }
    id: str
    name: str
    kind: str
    host: str | None = None
    user: str | None = None
    runtime: str
    runtime_resolved: str | None = Field(None, description="What auto stands for on the node (its agent says)")
    allow_gpu_sharing: bool
    status: Literal["online", "agent_lost", "waiting_for_agent", "draining"] = Field(
        description="online: its agent reports; agent_lost: it reported before and stopped; waiting_for_agent: never"
    )
    gpus: list[ComputeGpu]
    plan_version: int
    applied_version: int | None = Field(None, description="The plan version the agent runs; behind = applying")
    agent_seen_at: datetime | None = None
    checks: list[ReachabilityResult] = Field(
        default_factory=list, description="What the node's agent reached when it started (D23 §6.5)"
    )
    checks_at: datetime | None = Field(None, description="When its agent ran the checks")
    units: list[ComputeUnitView]


class DiscoveredNode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "gpu-box-7",
        "gpus": [ComputeGpu.EXAMPLE],
        "last_seen": "2026-12-21T10:00:00Z",
        "workers": 1,
    }
    id: str = Field(description="Its machine id, the node id it gets when added")
    gpus: list[ComputeGpu]
    last_seen: datetime
    workers: int = Field(description="Workers its agent runs now (one with every GPU until it is added)")
    checks: list[ReachabilityResult] = Field(
        default_factory=list, description="What its agent reached when it started (D23 §6.5, ISS-0686)"
    )
    checks_at: datetime | None = None


class ComputeUnitAction(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"action": "restart"}
    action: Literal["restart", "stop_now", "drain", "start"] = Field(
        description="restart: a fresh worker (clears a crash loop); stop_now: kill it, its step is queued again; "
        "drain: finish the step, then stop (the plan keeps it stopped); start: run a stopped unit"
    )


class ComputeRuntime(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "kubernetes",
        "label": "Kubernetes pods",
        "available": True,
        "reason": "a cluster the agent can reach (COMPUTE_KUBERNETES_CONTEXT), the Distributed plugin on its machine, "
        "COMPUTE_WORKER_IMAGE, ARTIFACT_STORE=s3 and, for GPUs, the NVIDIA device plugin",
    }
    id: Literal["auto", "process", "docker", "kubernetes"]
    label: str
    available: bool
    reason: str = ""


# -- one machine (D28) --------------------------------------------------------------------------------------------


class MachineWorker(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "worker_id": "lab-server-2/gpu0",
        "unit": "gpu0",
        "state": "running",
        "stale": False,
        "last_seen_at": "2026-12-18T11:42:05Z",
        "pid": 103436,
        "restarts": 0,
        "last_exit_code": None,
        "message": "",
        "pools": ["gpu"],
        "gpus": [0],
        "active_steps": 1,
        "current_job_ids": ["5b0e6a52-7d6c-4c1e-9a43-0d7e2b8f1a10"],
        "actions": ["restart", "stop_now", "drain"],
        "log": True,
    }
    worker_id: str = Field(description="'<machine>/<unit>' for a compute unit, else the pipeline-worker's id")
    unit: str | None = Field(None, description="Its unit's name when it is a planned compute unit")
    state: str = Field(description="What the agent reports (running, crash_loop, stopped…), else healthy or stale")
    stale: bool = Field(False, description="Its last heartbeat is older than the lost threshold")
    last_seen_at: datetime | None = None
    pid: int | None = None
    restarts: int = 0
    last_exit_code: int | None = None
    message: str = ""
    pools: list[str] = Field(default_factory=list)
    gpus: list[int] = Field(default_factory=list)
    active_steps: int = 0
    current_job_ids: list[str] = Field(default_factory=list, description="Live steps placed on its unit")
    actions: list[Literal["restart", "stop_now", "drain", "start"]] = Field(
        default_factory=list, description="Unit actions it takes; empty when the machine is not a node"
    )
    log: bool = Field(
        False,
        description="its log can be read (GET .../workers/{unit}/log): a unit of a machine whose node agent reports, or "
        "the API's worker in local mode",
    )


class MachineDetail(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "lab-server-2",
        "name": "lab-server-2",
        "status": "online",
        "machine": Machine.EXAMPLE,
        "node": None,
        "workers": [MachineWorker.EXAMPLE],
        "current": [QueueEntry.EXAMPLE],
        "checks": [ReachabilityResult.EXAMPLE],
        "checks_at": "2026-12-18T10:41:00Z",
        "counts_24h": {"completed": 62, "failed": 3, "cancelled": 0},
        "warning": None,
        "read_only": False,
    }
    id: str
    name: str
    status: Literal["online", "lost", "draining", "waiting_for_agent", "agent_lost"]
    machine: Machine | None = Field(None, description="Its row of GET /compute/machines; None when none reports")
    node: ComputeNodeView | None = Field(None, description="None when the machine is not a compute node")
    workers: list[MachineWorker]
    current: list[QueueEntry] = Field(description="Live steps running on, placed on or waiting for this machine")
    checks: list[ReachabilityResult] = Field(default_factory=list, description="Its agent's reachability checks")
    checks_at: datetime | None = None
    counts_24h: dict[str, int] = Field(description="Steps that ended here in the last 24 h, by status")
    warning: str | None = Field(None, description="Why part of the page is missing (Redis down, a plugin backend)")
    read_only: bool = Field(
        False,
        description="a project member's view (not a platform admin): only their projects' steps, no node, reachability "
        "checks or actions",
    )


class WorkerLogTail(Contract):
    """The end of a worker's log (D28 phase 3): redacted, at most 64 KB."""

    EXAMPLE: ClassVar[dict[str, Any]] = {
        "unit_id": "lab-server-2/gpu0",
        "available": True,
        "text": "INFO worker lab-server-2/gpu0 took step train of run e7f1\nINFO epoch 3/10 loss 0.412",
        "truncated": True,
        "size_bytes": 1843200,
        "detail": "",
        "source": "agent",
        "read_at": "2026-12-29T11:42:05Z",
    }
    unit_id: str
    available: bool = Field(description="false when the machine keeps no log of it; detail says why")
    text: str = Field(description="the last lines, secrets and URL credentials replaced with ***")
    truncated: bool = Field(description="the log holds more than these lines")
    size_bytes: int | None = Field(None, description="size of the whole log file, when it is a file")
    detail: str = ""
    source: Literal["agent", "api"] = Field(description="read by the machine's node agent, or the API's own log")
    read_at: datetime


class MachineStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000002",
        "node_id": "training_1",
        "project_id": "p_1a2b3c4d5e6f",
        "project_name": "NLP",
        "label": "Run #2 · training",
        "job_type": "model_training",
        "unit_id": "lab-server-2/gpu0",
        "status": "failed",
        "started_at": "2026-12-18T10:01:00Z",
        "ended_at": "2026-12-18T10:05:00Z",
        "duration_seconds": 240.0,
        "error": "CUDA out of memory",
    }
    execution_id: str
    node_id: str
    project_id: str
    project_name: str
    label: str = Field(description="e.g. 'Run #12 · training'")
    job_type: str
    unit_id: str | None = None
    status: Literal["completed", "failed", "cancelled"]
    started_at: datetime | None = None
    ended_at: datetime | None = None
    duration_seconds: float | None = None
    error: str | None = Field(None, description="The first line of the error, at most 300 characters")


class MachineStepPage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"items": [MachineStep.EXAMPLE], "next_cursor": None}
    items: list[MachineStep]
    next_cursor: str | None = Field(None, description="Pass as cursor for the next page; None on the last")
