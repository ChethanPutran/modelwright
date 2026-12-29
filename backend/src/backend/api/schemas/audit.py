"""Request and response models of the audit routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import UserRef


class AuditActionOption(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "role_changed", "label": "changed role"}
    id: Literal[
        "sign_in",
        "token_created",
        "token_revoked",
        "user_created",
        "role_changed",
        "user_disabled",
        "invite_sent",
        "member_added",
        "member_removed",
        "project_created",
        "project_deleted",
        "secret_created",
        "secret_updated",
        "secret_rotated",
        "secret_deleted",
        "plugin_installed",
        "plugin_enabled",
        "plugin_disabled",
        "plugin_changed",
        "plugin_uninstalled",
        "dataset_imported",
        "dataset_deleted",
        "run_started",
        "run_stopped",
        "run_deleted",
        "model_promoted",
        "deployment_created",
        "deployment_deleted",
        "deployment_stopped",
        "deployment_started",
        "deployment_key_created",
        "deployment_key_revoked",
        "deployment_policy_changed",
        "bundle_exported",
        "bundle_imported",
        "machine_registered",
        "settings_changed",
        "machine_revoked",
        "machine_log_viewed",
        "assistant_conversation_started",
        "assistant_proposal_decided",
        "comment_added",
        "comment_edited",
        "comment_resolved",
        "comment_deleted",
        "note_saved",
        "project_updated",
        "connection_created",
        "connection_updated",
        "connection_deleted",
        "user_deleted",
        "resource_renamed",
        "resource_updated",
        "resource_deleted",
    ]
    label: str = Field(description="text of the action chip")


class AuditChange(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"before": "viewer", "after": "developer"}
    before: str | None = Field(None)
    after: str | None = Field(None)


class AuditEvent(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ae_000482",
        "at": "2026-12-18T10:05:12Z",
        "actor": {"id": "u_chethan04", "name": "Chethan", "kind": "user"},
        "action": "secret_rotated",
        "resource_type": "secret",
        "resource_id": "S3_SECRET_ACCESS_KEY",
        "resource_label": "S3_SECRET_ACCESS_KEY",
        "summary": "S3_SECRET_ACCESS_KEY",
        "project_id": "p_1a2b3c4d5e6f",
        "ip": "10.0.4.17",
        "client": "web",
        "outcome": "success",
    }
    id: str
    at: datetime
    actor: UserRef = Field(description="kind 'system' for scheduled or worker actions")
    action: str = Field(description="AuditAction id")
    resource_type: str = Field(description="AuditResourceType id")
    resource_id: str
    resource_label: str
    summary: str = Field(description="the 'Resource' column text, e.g. 'Ravi: viewer → developer'")
    project_id: str | None = Field(None)
    ip: str | None = Field(None)
    client: str = Field(description="e.g. 'web', 'CLI 0.4.1', 'SDK 0.4.1', 'worker lab-server-2', 'api'")
    outcome: Literal["success", "denied", "failed"]


class AuditEventDetail(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "event": {
            "id": "ae_000482",
            "at": "2026-12-18T10:05:12Z",
            "actor": {"id": "u_chethan04", "name": "Chethan", "kind": "user"},
            "action": "secret_rotated",
            "resource_type": "secret",
            "resource_id": "S3_SECRET_ACCESS_KEY",
            "resource_label": "S3_SECRET_ACCESS_KEY",
            "summary": "S3_SECRET_ACCESS_KEY",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.17",
            "client": "web",
            "outcome": "success",
        },
        "request_id": "req_7f9e2c",
        "changes": {},
        "context": {"rotation": "manual"},
    }
    event: AuditEvent
    request_id: str | None = Field(None)
    changes: dict[str, AuditChange] = Field(description="field → before/after, empty for actions without a diff")
    context: dict[str, str] = Field(description="extra facts, e.g. replicas, size")


class AuditEventPage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "items": [
            {
                "id": "ae_000482",
                "at": "2026-12-18T10:05:12Z",
                "actor": {"id": "u_chethan04", "name": "Chethan", "kind": "user"},
                "action": "secret_rotated",
                "resource_type": "secret",
                "resource_id": "S3_SECRET_ACCESS_KEY",
                "resource_label": "S3_SECRET_ACCESS_KEY",
                "summary": "S3_SECRET_ACCESS_KEY",
                "project_id": "p_1a2b3c4d5e6f",
                "ip": "10.0.4.17",
                "client": "web",
                "outcome": "success",
            }
        ],
        "next_cursor": "eyJhdCI6IjIwMjYtMTItMThUMTA6MDU6MTJaIn0",
        "total": 48,
    }
    items: list[AuditEvent]
    next_cursor: str | None = Field(None)
    total: int = Field(description="events matching the filters (for 'Showing 1–12 of 48')")


class AuditFacets(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "actions": [
            {"id": "model_promoted", "label": "promoted model"},
            {"id": "deployment_created", "label": "deployed"},
            {"id": "secret_rotated", "label": "rotated secret"},
            {"id": "role_changed", "label": "changed role"},
            {"id": "run_stopped", "label": "stopped run"},
            {"id": "bundle_exported", "label": "exported bundle"},
            {"id": "token_created", "label": "created token"},
            {"id": "dataset_deleted", "label": "deleted"},
            {"id": "resource_deleted", "label": "deleted"},
        ],
        "resource_types": [
            {"id": "model", "label": "Models"},
            {"id": "deployment", "label": "Deployments"},
            {"id": "secret", "label": "Secrets"},
            {"id": "user", "label": "People"},
            {"id": "run", "label": "Runs"},
            {"id": "bundle", "label": "Bundles"},
            {"id": "token", "label": "Tokens"},
            {"id": "dataset", "label": "Datasets"},
        ],
        "retention_days": 365,
    }
    actions: list[AuditActionOption]
    resource_types: list[AuditResourceTypeOption]
    retention_days: int


class AuditResourceTypeOption(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "run", "label": "Runs"}
    id: Literal[
        "user",
        "token",
        "invite",
        "project",
        "secret",
        "plugin",
        "dataset",
        "run",
        "model",
        "deployment",
        "bundle",
        "machine",
        "setting",
        "assistant",
        "recipe",
        "sweep",
        "labeling_task",
        "comment",
        "note",
        "connection",
    ]
    label: str


AUDIT_EVENTS_EXAMPLE: dict[str, Any] = {
    "items": [
        {
            "id": "ae_000482",
            "at": "2026-12-18T11:42:00+05:30",
            "actor": {"id": "u_1a2b3c", "name": "Asha", "initials": "AK", "kind": "user"},
            "action": "model_promoted",
            "resource_type": "model",
            "resource_id": "retina-classifier",
            "resource_label": "retina-classifier v3",
            "summary": "retina-classifier v3 → production",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.21",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000481",
            "at": "2026-12-18T11:40:00+05:30",
            "actor": {"id": "u_1a2b3c", "name": "Asha", "initials": "AK", "kind": "user"},
            "action": "deployment_created",
            "resource_type": "deployment",
            "resource_id": "dep-7f3a",
            "resource_label": "dep-7f3a",
            "summary": "dep-7f3a · Docker · 2 replicas",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.21",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000480",
            "at": "2026-12-18T10:05:00+05:30",
            "actor": {"id": "u_chethan04", "name": "Chethan", "initials": "CH", "kind": "user"},
            "action": "secret_rotated",
            "resource_type": "secret",
            "resource_id": "S3_SECRET_ACCESS_KEY",
            "resource_label": "S3_SECRET_ACCESS_KEY",
            "summary": "S3_SECRET_ACCESS_KEY",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.17",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000479",
            "at": "2026-12-18T09:31:00+05:30",
            "actor": {"id": "u_chethan04", "name": "Chethan", "initials": "CH", "kind": "user"},
            "action": "role_changed",
            "resource_type": "user",
            "resource_id": "u_ravi03",
            "resource_label": "Ravi",
            "summary": "Ravi: Viewer → Editor",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.17",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000478",
            "at": "2026-12-18T08:03:00+05:30",
            "actor": {"id": "u_system02", "name": "System", "initials": "SY", "kind": "system"},
            "action": "run_stopped",
            "resource_type": "run",
            "resource_id": "c1d2e3f4-0000-4000-8000-000000000010",
            "resource_label": "run #10",
            "summary": "run #10 · out of GPU memory",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": None,
            "client": "worker lab-server-2",
            "outcome": "success",
        },
        {
            "id": "ae_000477",
            "at": "2026-12-17T18:20:00+05:30",
            "actor": {"id": "u_ravi03", "name": "Ravi", "initials": "RV", "kind": "user"},
            "action": "bundle_exported",
            "resource_type": "bundle",
            "resource_id": "bx_5e21c0",
            "resource_label": "vision-experiments.mwbundle",
            "summary": "vision-experiments.mwbundle (1.2 GB)",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.33",
            "client": "CLI 0.4.1",
            "outcome": "success",
        },
        {
            "id": "ae_000476",
            "at": "2026-12-17T16:02:00+05:30",
            "actor": {"id": "u_chethan04", "name": "Chethan", "initials": "CH", "kind": "user"},
            "action": "token_created",
            "resource_type": "token",
            "resource_id": "t_ci",
            "resource_label": "ci-pipeline",
            "summary": "ci-pipeline · scope runs:write",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.17",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000475",
            "at": "2026-12-17T14:47:00+05:30",
            "actor": {"id": "u_ravi03", "name": "Ravi", "initials": "RV", "kind": "user"},
            "action": "dataset_deleted",
            "resource_type": "dataset",
            "resource_id": "fundus-2024-draft",
            "resource_label": "fundus-2024-draft",
            "summary": "dataset fundus-2024-draft",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.33",
            "client": "SDK 0.4.1",
            "outcome": "success",
        },
        {
            "id": "ae_000474",
            "at": "2026-12-14T17:11:00+05:30",
            "actor": {"id": "u_1a2b3c", "name": "Asha", "initials": "AK", "kind": "user"},
            "action": "deployment_created",
            "resource_type": "deployment",
            "resource_id": "dep-61c0",
            "resource_label": "dep-61c0",
            "summary": "dep-61c0 · retina-small v2",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.21",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000473",
            "at": "2026-12-14T12:30:00+05:30",
            "actor": {"id": "u_chethan04", "name": "Chethan", "initials": "CH", "kind": "user"},
            "action": "role_changed",
            "resource_type": "user",
            "resource_id": "u_1a2b3c",
            "resource_label": "Asha",
            "summary": "Asha: Editor → Owner",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.17",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000472",
            "at": "2026-12-14T09:02:00+05:30",
            "actor": {"id": "u_ravi03", "name": "Ravi", "initials": "RV", "kind": "user"},
            "action": "resource_deleted",
            "resource_type": "run",
            "resource_id": "c1d2e3f4-0000-4000-8000-000000000006",
            "resource_label": "run #6 artifacts",
            "summary": "run #6 artifacts (3.4 GB)",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": "10.0.4.33",
            "client": "web",
            "outcome": "success",
        },
        {
            "id": "ae_000471",
            "at": "2026-12-13T22:15:00+05:30",
            "actor": {"id": "u_system02", "name": "System", "initials": "SY", "kind": "system"},
            "action": "secret_rotated",
            "resource_type": "secret",
            "resource_id": "HF_TOKEN",
            "resource_label": "HF_TOKEN",
            "summary": "HF_TOKEN · scheduled rotation",
            "project_id": "p_1a2b3c4d5e6f",
            "ip": None,
            "client": "api",
            "outcome": "success",
        },
    ],
    "next_cursor": "eyJhdCI6IjIwMjYtMTItMTNUMjI6MTU6MDBaIn0",
    "total": 48,
}
