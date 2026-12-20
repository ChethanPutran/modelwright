"""Response models of the activity feed and notifications."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import ActorRef


class ActivityEvent(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ev_812",
        "actor": {"user_id": "u_7a1", "name": "Asha K", "initials": "AK"},
        "verb": "model_promoted",
        "text": "Asha promoted retina-classifier v3 to production",
        "target": {"kind": "model_version", "id": "m_retina:3", "label": "retina-classifier v3"},
        "created_at": "2026-12-18T08:10:00Z",
    }
    id: str
    actor: ActorRef | None = Field(None, description="null for system events")
    verb: Literal[
        "run_started",
        "run_finished",
        "run_failed",
        "sweep_finished",
        "dataset_uploaded",
        "model_promoted",
        "comment_added",
        "project_created",
        "member_added",
    ]
    text: str = Field(description="rendered sentence from the backend")
    target: ObjectRef | None = Field(None)
    created_at: datetime


class Notification(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "n_3301",
        "kind": "run_failed",
        "category": "alert",
        "severity": "error",
        "title": "Run #10 failed",
        "text": "Training ran out of GPU memory at batch 64.",
        "actor": None,
        "target": {"kind": "run", "id": "e10...", "label": "#10"},
        "project_id": "p_3f9a1c2b7d10",
        "read": False,
        "created_at": "2026-12-18T08:03:00Z",
    }
    id: str
    kind: Literal[
        "run_finished",
        "run_failed",
        "run_stopped",
        "run_interrupted",
        "deployment_alert",
        "rollout_finished",
        "rollout_rolled_back",
        "rollout_failed",
        "comment_reply",
        "added_to_project",
        "sweep_finished",
        "export_ready",
        "drift_warning",
        "mention",
        "automation_finished",
        "automation_failed",
        "deployment_unhealthy",
        "sweep_failed",
        "import_finished",
        "import_failed",
        "secret_rotation_due",
    ]
    category: Literal["mention", "alert", "info"] = Field(description="drives the filter chips")
    severity: Literal["success", "warning", "error", "info"]
    title: str
    text: str
    actor: ActorRef | None = Field(None, description="for mentions")
    target: ObjectRef = Field(description="what clicking opens")
    project_id: str
    read: bool
    created_at: datetime


class NotificationCounts(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"unread": 4, "mentions_unread": 1, "alerts_unread": 2}
    unread: int
    mentions_unread: int
    alerts_unread: int


class NotificationUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"read": True}
    read: bool


class ObjectRef(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"kind": "run", "id": "6c1e5c1e-...", "label": "#12"}
    kind: Literal[
        "run",
        "model_version",
        "dataset",
        "sweep",
        "pipeline",
        "model_graph",
        "artifact",
        "deployment",
        "evaluation_report",
        "automation",
        "comment",
        "project",
        "secret",
    ]
    id: str
    label: str


class NotificationKindSetting(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "deployment_unhealthy",
        "group": "Deployments",
        "label": "Deployment unhealthy",
        "description": "A deployment loses replicas or stops responding",
        "enabled": True,
    }
    kind: str
    group: str = Field(description="heading on the settings screen")
    label: str
    description: str
    enabled: bool


class NotificationSettings(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"kinds": [NotificationKindSetting.EXAMPLE]}
    kinds: list[NotificationKindSetting] = Field(description="every kind the platform sends, in display order")


class NotificationSettingsUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"kinds": {"run_finished": False, "deployment_unhealthy": True}}
    kinds: dict[str, bool] = Field(description="kind -> receive it; kinds not listed keep their setting")
