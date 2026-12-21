"""Planned contracts: admin screens (docs/design/d21-screen-api-contracts.md)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.api.schemas.audit import (
    AuditActionOption,
    AuditChange,
    AuditEvent,
    AuditEventDetail,
    AuditEventPage,
    AuditFacets,
    AuditResourceTypeOption,
)
from backend.api.schemas.bundles import (
    BundleExport,
    BundleExportAccepted,
    BundleExportPreview,
    BundleExportRequest,
    BundleGroup,
    BundleItem,
    BundleItemChoice,
    BundleItemOption,
)
from backend.api.schemas.compute import (
    ComputeBackend,
    GpuSpec,
    Machine,
    MachineHardware,
    MachineUsage,
    MachineUtilizationSeries,
    QueueEntry,
    UtilizationPoint,
)
from backend.api.schemas.invites import Invite, InviteRequest
from backend.api.schemas.sdk import SdkClient, SdkInfo, SdkSnippet
from backend.api.schemas.secrets import Secret, SecretCreate, SecretRotate, SecretUpdate, SecretUseEvent

router = APIRouter()


AuditActionOption.model_rebuild()
AuditChange.model_rebuild()
AuditEvent.model_rebuild()
AuditEventDetail.model_rebuild()
AuditEventPage.model_rebuild()
AuditFacets.model_rebuild()
AuditResourceTypeOption.model_rebuild()
BundleExport.model_rebuild()
BundleExportAccepted.model_rebuild()
BundleExportPreview.model_rebuild()
BundleExportRequest.model_rebuild()
BundleGroup.model_rebuild()
BundleItem.model_rebuild()
BundleItemChoice.model_rebuild()
BundleItemOption.model_rebuild()
ComputeBackend.model_rebuild()
GpuSpec.model_rebuild()
Invite.model_rebuild()
InviteRequest.model_rebuild()
Machine.model_rebuild()
MachineHardware.model_rebuild()
MachineUsage.model_rebuild()
MachineUtilizationSeries.model_rebuild()
QueueEntry.model_rebuild()
SdkClient.model_rebuild()
SdkInfo.model_rebuild()
SdkSnippet.model_rebuild()
Secret.model_rebuild()
SecretCreate.model_rebuild()
SecretRotate.model_rebuild()
SecretUpdate.model_rebuild()
SecretUseEvent.model_rebuild()
UtilizationPoint.model_rebuild()

CLASSROOM_STUDENTS_EXAMPLE: dict[str, Any] = {
    "items": [
        {
            "user_id": "u_ananya03",
            "name": "Ananya Rao",
            "status": "submitted",
            "gpu_hours_used": 1.4,
            "gpu_quota_hours": 2.0,
            "metric_value": 1.38,
            "validation_errors": 0,
            "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a1",
        },
        {
            "user_id": "u_karthik05",
            "name": "Karthik M",
            "status": "submitted",
            "gpu_hours_used": 1.9,
            "gpu_quota_hours": 2.0,
            "metric_value": 1.41,
            "validation_errors": 0,
            "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a2",
        },
        {
            "user_id": "u_fatima03",
            "name": "Fatima Khan",
            "status": "submitted",
            "gpu_hours_used": 1.1,
            "gpu_quota_hours": 2.0,
            "metric_value": 1.45,
            "validation_errors": 0,
            "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a3",
        },
        {
            "user_id": "u_rohan00",
            "name": "Rohan Das",
            "status": "submitted",
            "gpu_hours_used": 2.0,
            "gpu_quota_hours": 2.0,
            "metric_value": 1.52,
            "validation_errors": 1,
            "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a4",
        },
        {
            "user_id": "u_meera03",
            "name": "Meera Iyer",
            "status": "in_progress",
            "gpu_hours_used": 0.8,
            "gpu_quota_hours": 2.0,
            "metric_value": 1.66,
            "validation_errors": 2,
            "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a5",
        },
        {
            "user_id": "u_joseph04",
            "name": "Joseph T",
            "status": "in_progress",
            "gpu_hours_used": 1.6,
            "gpu_quota_hours": 2.0,
            "metric_value": 1.74,
            "validation_errors": 3,
            "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a6",
        },
        {
            "user_id": "u_divya00",
            "name": "Divya S",
            "status": "not_started",
            "gpu_hours_used": 0.0,
            "gpu_quota_hours": 2.0,
            "metric_value": None,
            "validation_errors": None,
            "execution_id": None,
        },
        {
            "user_id": "u_arjun05",
            "name": "Arjun P",
            "status": "not_started",
            "gpu_hours_used": 0.0,
            "gpu_quota_hours": 2.0,
            "metric_value": None,
            "validation_errors": None,
            "execution_id": None,
        },
    ],
    "next_cursor": "eyJvZmZzZXQiOjh9",
    "total": 24,
}

CLASSROOM_RESULTS_EXAMPLE: list[dict[str, Any]] = [
    {
        "user_id": "u_ananya",
        "name": "Ananya",
        "value": 1.38,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000100",
    },
    {
        "user_id": "u_karthik",
        "name": "Karthik",
        "value": 1.41,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000101",
    },
    {
        "user_id": "u_fatima",
        "name": "Fatima",
        "value": 1.45,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000102",
    },
    {
        "user_id": "u_rohan",
        "name": "Rohan",
        "value": 1.52,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000103",
    },
    {
        "user_id": "u_sana",
        "name": "Sana",
        "value": 1.55,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000104",
    },
    {
        "user_id": "u_vikram",
        "name": "Vikram",
        "value": 1.58,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000105",
    },
    {
        "user_id": "u_lakshmi",
        "name": "Lakshmi",
        "value": 1.6,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000106",
    },
    {
        "user_id": "u_nikhil",
        "name": "Nikhil",
        "value": 1.63,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000107",
    },
    {
        "user_id": "u_priya",
        "name": "Priya",
        "value": 1.67,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000108",
    },
    {
        "user_id": "u_omar",
        "name": "Omar",
        "value": 1.71,
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000109",
    },
]
