"""Request and response models of the secrets routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import UserRef


class Secret(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "S3_SECRET_ACCESS_KEY",
        "scope": "project",
        "execution_id": None,
        "scope_label": "Project",
        "stages": ["storage"],
        "created_by": {"id": "u_chethan04", "name": "Chethan", "kind": "user"},
        "created_at": "2026-06-23T09:00:00Z",
        "rotated_at": "2026-06-23T09:00:00Z",
        "rotation_policy_days": 180,
        "own_rotation_policy": True,
        "rotation_due_at": "2026-12-20T09:00:00Z",
        "rotation_state": "due_soon",
    }
    name: str
    scope: Literal["project", "run"]
    execution_id: str | None = Field(None, description="set when scope is run")
    scope_label: str = Field(description="e.g. 'Project', 'Run #12 only'")
    stages: list[str] = Field(description="stage ids from GET /pipelines/stages")
    created_by: UserRef
    created_at: datetime
    rotated_at: datetime
    rotation_policy_days: int | None = Field(
        None, description="days between rotations: the secret's own, else the project default; None = no policy"
    )
    own_rotation_policy: bool = Field(False, description="true when rotation_policy_days was set on this secret")
    rotation_due_at: datetime | None = Field(None)
    rotation_state: Literal["ok", "due_soon", "overdue", "no_policy"]


class SecretCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "KAGGLE_KEY",
        "value": "<pasted value>",
        "scope": "project",
        "execution_id": None,
        "stages": ["data_collection"],
        "rotation_policy_days": 90,
    }
    name: str = Field(description="upper-case env-style name")
    value: str = Field(description="write-only")
    scope: Literal["project", "run"] = Field(description="default project")
    execution_id: str | None = Field(None, description="required when scope is run")
    stages: list[str] = Field(description="at least one stage id")
    rotation_policy_days: int | None = Field(
        None, ge=1, le=3650, description="rotate every this many days; null follows the project default"
    )
    kind: str | None = Field(
        None, description="optional id from GET /secrets/types: the value is checked against that credential format"
    )


class SecretKindInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "example_kind",
        "label": "Example credential",
        "provider": "example",
        "used_for": "An example connection",
        "format_hint": "What to paste",
        "placeholder": "example-value",
        "suggested_name": "EXAMPLE_KEY",
    }
    id: str
    label: str
    provider: str = Field(description="aws, gcp, azure or huggingface")
    used_for: str
    format_hint: str = Field(description="what to paste")
    placeholder: str
    suggested_name: str


class SecretRotate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"value": "<new value>"}
    value: str = Field(description="the new value, write-only")


class SecretUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"stages": ["data_collection", "finetuning"]}
    scope: Literal["project", "run"] | None = Field(None)
    execution_id: str | None = Field(None)
    stages: list[str] | None = Field(None)
    rotation_policy_days: int | None = Field(
        None, ge=1, le=3650, description="send to set it; send null to return to the project default"
    )


class SecretUseEvent(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "su_01",
        "name": "HF_TOKEN",
        "outcome": "denied",
        "execution_id": "c1d2e3f4-0000-4000-8000-000000000012",
        "stage": "deployment",
        "description": "Access denied to deployment stage",
        "at": "2026-12-17T10:00:00+05:30",
    }
    id: str
    name: str = Field(description="secret name")
    outcome: Literal["read", "denied"]
    execution_id: str | None = Field(None)
    stage: str | None = Field(None, description="stage id")
    description: str = Field(description="e.g. 'Read by run #12 · fine-tuning'")
    at: datetime
