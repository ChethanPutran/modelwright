"""Planned contracts: admin screens (docs/design/d21-screen-api-contracts.md)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from fastapi import APIRouter
from pydantic import Field

from backend.api.planned.base import planned
from backend.api.schemas.audit import (
    AuditActionOption,
    AuditChange,
    AuditEvent,
    AuditEventDetail,
    AuditEventPage,
    AuditFacets,
    AuditResourceTypeOption,
)
from backend.api.schemas.base import Contract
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


class Assignment(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "as_3",
        "title": "Assignment 3",
        "brief": "Replace LayerNorm with RMSNorm and add rotary embeddings",
        "starting_point": "Starting from the GPT-style decoder (Block × 6) on tiny-shakespeare · CPU-friendly recipe",
        "due_at": "2027-01-09T23:59:00+05:30",
        "starter_bundle": {
            "id": "cb_12",
            "title": "Assignment 3 starter",
            "export_id": "bx_5e21c0",
            "file_name": "dl501-a3-starter.mwbundle",
            "published_at": "2026-12-12T10:00:00Z",
        },
        "gpu_quota_hours": 2.0,
        "metric": {"name": "val_loss", "label": "Val loss", "direction": "min"},
        "baseline_value": 1.62,
        "stats": {
            "total": 24,
            "submitted": 14,
            "in_progress": 7,
            "not_started": 3,
            "reminders_sent": 3,
            "best_value": 1.38,
        },
    }
    id: str
    title: str
    brief: str
    starting_point: str
    due_at: datetime
    starter_bundle: ClassroomBundle | None = Field(None)
    gpu_quota_hours: float = Field(description="per student")
    metric: AssignmentMetric
    baseline_value: float | None = Field(None, description="the starter bundle's result")
    stats: AssignmentStats


class AssignmentMetric(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "val_loss", "label": "Val loss", "direction": "min"}
    name: str = Field(description="metric key in run metrics")
    label: str
    direction: Literal["min", "max"] = Field(description="'lower is better' when min")


class AssignmentResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "user_id": "u_51aa01",
        "name": "Ananya",
        "value": 1.38,
        "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a1",
    }
    user_id: str
    name: str
    value: float
    execution_id: str


class AssignmentStats(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "total": 24,
        "submitted": 14,
        "in_progress": 7,
        "not_started": 3,
        "reminders_sent": 3,
        "best_value": 1.38,
    }
    total: int
    submitted: int
    in_progress: int
    not_started: int
    reminders_sent: int
    best_value: float | None = Field(None)


class AssignmentSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "as_3", "title": "Assignment 3", "due_at": "2027-01-09T23:59:00+05:30"}
    id: str
    title: str
    due_at: datetime


class Classroom(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "project_id": "p_9e8d7c6b5a40",
        "code": "DL 501",
        "title": "Transformers",
        "student_count": 24,
        "viewer_role": "instructor",
        "assignments": [{"id": "as_3", "title": "Assignment 3", "due_at": "2027-01-09T23:59:00+05:30"}],
    }
    project_id: str
    code: str = Field(description="e.g. 'DL 501'")
    title: str
    student_count: int
    viewer_role: Literal["instructor", "student"]
    assignments: list[AssignmentSummary]


class ClassroomBundle(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "cb_12",
        "title": "Assignment 3 starter",
        "export_id": "bx_5e21c0",
        "file_name": "dl501-a3-starter.mwbundle",
        "published_at": "2026-12-12T10:00:00Z",
    }
    id: str
    title: str
    export_id: str = Field(description="BundleExport id")
    file_name: str
    published_at: datetime


class ClassroomBundlePublish(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"export_id": "bx_5e21c0", "title": "Assignment 3 starter"}
    export_id: str
    title: str


class StudentProgress(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "user_id": "u_51ab02",
        "name": "Rohan Das",
        "status": "submitted",
        "gpu_hours_used": 2.0,
        "gpu_quota_hours": 2.0,
        "metric_value": 1.52,
        "validation_errors": 1,
        "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a4",
    }
    user_id: str
    name: str
    status: Literal["submitted", "in_progress", "not_started"]
    gpu_hours_used: float
    gpu_quota_hours: float
    metric_value: float | None = Field(None)
    validation_errors: int | None = Field(None, description="None when not started")
    execution_id: str | None = Field(None, description="the submitted or latest run")


class StudentProgressPage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"items": [], "next_cursor": None, "total": 24}
    items: list[StudentProgress]
    next_cursor: str | None = Field(None)
    total: int = Field(description="for 'Showing 8 of 24'")


Assignment.model_rebuild()
AssignmentMetric.model_rebuild()
AssignmentResult.model_rebuild()
AssignmentStats.model_rebuild()
AssignmentSummary.model_rebuild()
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
Classroom.model_rebuild()
ClassroomBundle.model_rebuild()
ClassroomBundlePublish.model_rebuild()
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
StudentProgress.model_rebuild()
StudentProgressPage.model_rebuild()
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

planned(
    router,
    "GET",
    "/classroom",
    screen="Classroom",
    summary="The course in X-Project-Id: title, code, student count, the caller's role and the assignments (tabs).",
    response=Classroom,
)
planned(
    router,
    "GET",
    "/classroom/assignments/{assignment_id}",
    screen="Classroom",
    summary="An assignment with its brief, due date, starter bundle, quota, metric, baseline and status counts.",
    response=Assignment,
)
planned(
    router,
    "GET",
    "/classroom/assignments/{assignment_id}/students",
    screen="Classroom",
    summary="Students' progress, sorted.",
    response=StudentProgressPage,
    example=CLASSROOM_STUDENTS_EXAMPLE,
    query={
        "limit": "int - default 8, max 200",
        "cursor": "str",
        "sort": "Literal['status','name','metric','gpu_hours'] - default status",
    },
)
planned(
    router,
    "GET",
    "/classroom/assignments/{assignment_id}/results",
    screen="Classroom",
    summary="Final metric of every submitted run, best first, for the chart.",
    response=list[AssignmentResult],
    example=CLASSROOM_RESULTS_EXAMPLE,
    query={"limit": "int - default 10"},
)
planned(
    router,
    "GET",
    "/classroom/bundles",
    screen="Classroom",
    summary="Bundles published to the course (Bundles tab).",
    response=list[ClassroomBundle],
)
planned(
    router,
    "POST",
    "/classroom/bundles",
    screen="Classroom",
    summary="'Publish Bundle…': make a finished export available to the students.",
    response=ClassroomBundle,
    request=ClassroomBundlePublish,
    status_code=201,
)
