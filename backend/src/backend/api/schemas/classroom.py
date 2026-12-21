"""Request and response models of the classroom routes (contracts from docs/design/d21, screen "Classroom").

The read models are the d21 contracts; ``ClassroomSetup``, ``AssignmentCreate``, ``StudentEnrol`` and
``SubmissionUpdate`` are the instructor and student writes the screen needs and the contract did not list.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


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


class ClassroomSetup(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"code": "DL 501", "title": "Transformers"}
    code: str = Field(min_length=1, max_length=32, description="e.g. 'DL 501'")
    title: str = Field(min_length=1, max_length=120)


class AssignmentCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "title": "Assignment 3",
        "brief": "Replace LayerNorm with RMSNorm",
        "starting_point": "GPT-style decoder on tiny-shakespeare",
        "due_at": "2027-01-09T23:59:00+05:30",
        "gpu_quota_hours": 2.0,
        "metric": {"name": "val_loss", "label": "Val loss", "direction": "min"},
        "baseline_value": 1.62,
        "starter_bundle_id": None,
    }
    title: str = Field(min_length=1, max_length=120)
    brief: str = Field("", max_length=4000)
    starting_point: str = Field("", max_length=500)
    due_at: datetime
    gpu_quota_hours: float = Field(2.0, gt=0, le=1000, description="per student")
    metric: AssignmentMetric
    baseline_value: float | None = Field(None)
    starter_bundle_id: str | None = Field(None, description="a bundle published to this course")


class StudentEnrol(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"user_id": "u_ananya03", "name": "Ananya Rao"}
    user_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)


class SubmissionUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "c1d2e3f4-0000-4000-8000-0000000000a1",
        "model_name": "rmsnorm-gpt",
        "gpu_hours_used": 1.4,
        "submit": True,
    }
    user_id: str | None = Field(None, description="the student; an instructor may record for one, default the caller")
    execution_id: str | None = Field(None, description="a run of this project; its metric and validation are read")
    model_name: str | None = Field(None, description="a registry model produced by the run")
    metric_value: float | None = Field(None, description="overrides the value read from the run")
    gpu_hours_used: float | None = Field(None, ge=0)
    validation_errors: int | None = Field(None, ge=0)
    submit: bool = Field(False, description="hand the work in (otherwise the student is in progress)")


Assignment.model_rebuild()
AssignmentMetric.model_rebuild()
AssignmentCreate.model_rebuild()
AssignmentResult.model_rebuild()
AssignmentStats.model_rebuild()
AssignmentSummary.model_rebuild()
Classroom.model_rebuild()
ClassroomBundle.model_rebuild()
ClassroomBundlePublish.model_rebuild()
ClassroomSetup.model_rebuild()
StudentEnrol.model_rebuild()
StudentProgress.model_rebuild()
StudentProgressPage.model_rebuild()
SubmissionUpdate.model_rebuild()
