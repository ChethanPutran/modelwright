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
        None, description="joined with a registration token that is not revoked; None in local mode"
    )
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
        "command": "REDIS_URL=redis://***@10.0.4.2:6379/0 MW_JOIN_TOKEN=mwj_9c… python -m backend.core.pipeline.engine.orchestration.runner pipeline-worker",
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
    }
    id: str
    label: str
    state: Literal["available", "unavailable", "coming_soon"]
    reason: str
    required_settings: list[str]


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
    host: str = Field(min_length=1)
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
