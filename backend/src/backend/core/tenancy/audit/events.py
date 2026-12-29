"""What the audit log records (d17 §13, d21 "AuditLog"): the actions, resource types, and which API writes they are.

An audited request is one whose method and path match a rule in ``RULES``. The auth middleware records it with its
outcome; the route may add details (``annotate``): the resource label, a summary, a before/after change, or a more
precise action (a ``PATCH /auth/users/{id}`` that disables the user is ``user_disabled``, not ``role_changed``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from starlette.requests import Request

# Action id -> the text of the action chip. Only actions the platform records today are listed (the filters offer
# these); the contract's other actions (sign-in, model promotion) come with their features.
ACTION_LABELS: dict[str, str] = {
    "token_created": "created token",
    "token_revoked": "revoked token",
    "user_created": "created user",
    "role_changed": "changed role",
    "user_disabled": "disabled user",
    "invite_sent": "invited",
    "member_added": "added member",
    "member_removed": "removed member",
    "project_created": "created project",
    "project_deleted": "deleted project",
    "secret_created": "created secret",
    "secret_updated": "edited secret",
    "secret_rotated": "rotated secret",
    "secret_deleted": "deleted secret",
    "dataset_imported": "imported dataset",
    "dataset_deleted": "deleted dataset",
    "run_started": "started run",
    "run_stopped": "stopped run",
    "run_deleted": "deleted run",
    "deployment_created": "deployed",
    "deployment_deleted": "removed deployment",
    "deployment_stopped": "stopped a deployment",
    "deployment_started": "started a deployment",
    "deployment_key_created": "created an API key of a deployment",
    "deployment_key_revoked": "revoked an API key of a deployment",
    "deployment_policy_changed": "changed the serving settings of a deployment",
    "bundle_exported": "exported bundle",
    "bundle_imported": "imported bundle",
    "machine_registered": "registered machine",
    "settings_changed": "changed settings",
    "machine_revoked": "revoked machine",
    "machine_log_viewed": "viewed a worker's log",
    "plugin_installed": "installed plugin",
    "plugin_changed": "changed plugin",
    "plugin_uninstalled": "uninstalled plugin",
    "assistant_conversation_started": "started assistant conversation",
    "assistant_proposal_decided": "decided assistant proposal",
    "comment_added": "commented",
    "comment_edited": "edited comment",
    "comment_resolved": "resolved comment",
    "comment_deleted": "deleted comment",
    "note_saved": "saved note",
    "project_updated": "updated project",
    "connection_created": "added connection",
    "connection_updated": "edited connection",
    "connection_deleted": "removed connection",
    "user_deleted": "deleted user",
    "resource_renamed": "renamed",
    "resource_updated": "edited",
    "resource_deleted": "deleted",
}

RESOURCE_TYPE_LABELS: dict[str, str] = {
    "user": "People",
    "token": "Tokens",
    "invite": "Invites",
    "project": "Projects",
    "secret": "Secrets",
    "dataset": "Datasets",
    "run": "Runs",
    "model": "Models",
    "deployment": "Deployments",
    "bundle": "Bundles",
    "machine": "Machines",
    "setting": "Settings",
    "plugin": "Plugins",
    "assistant": "Assistant",
    "recipe": "Recipes",
    "sweep": "Sweeps",
    "labeling_task": "Labeling",
    "comment": "Comments",
    "note": "Notes",
    "connection": "Storage connections",
}

OUTCOMES = ("success", "denied", "failed")
HTTP_OK_BELOW = 400
DENIED_STATUSES = (401, 403)


@dataclass(frozen=True)
class AuditRule:
    """An API write that is audited: ``pattern`` matches the path relative to the API prefix. A named group ``id`` is
    the resource id; ``project`` names the project the event belongs to when it is in the path."""

    method: str
    pattern: re.Pattern[str]
    action: str
    resource_type: str


def _rule(method: str, path: str, action: str, resource_type: str) -> AuditRule:
    return AuditRule(method, re.compile(f"^{path}/?$"), action, resource_type)


_ID = "(?P<id>[^/]+)"
RULES: tuple[AuditRule, ...] = (
    _rule("POST", "/auth/tokens", "token_created", "token"),
    _rule("DELETE", f"/auth/tokens/{_ID}", "token_revoked", "token"),
    _rule("POST", "/auth/users", "user_created", "user"),
    _rule("PATCH", f"/auth/users/{_ID}", "role_changed", "user"),
    _rule("POST", "/auth/invites", "invite_sent", "invite"),
    _rule("POST", f"/auth/invites/{_ID}/resend", "invite_sent", "invite"),
    _rule("DELETE", f"/auth/invites/{_ID}", "resource_deleted", "invite"),
    _rule("POST", "/projects", "project_created", "project"),
    _rule("DELETE", "/projects/(?P<project>(?P<id>[^/]+))", "project_deleted", "project"),
    _rule("PUT", f"/projects/(?P<project>[^/]+)/members/{_ID}", "member_added", "user"),
    _rule("DELETE", f"/projects/(?P<project>[^/]+)/members/{_ID}", "member_removed", "user"),
    _rule("POST", "/data-sources/connections", "connection_created", "connection"),
    _rule("PATCH", f"/data-sources/connections/{_ID}", "connection_updated", "connection"),
    _rule("DELETE", f"/data-sources/connections/{_ID}", "connection_deleted", "connection"),
    _rule("DELETE", f"/auth/users/{_ID}", "user_deleted", "user"),
    _rule("PATCH", f"/labeling-tasks/{_ID}", "resource_updated", "labeling_task"),
    _rule("PATCH", f"/sweeps/{_ID}", "resource_renamed", "sweep"),
    _rule("POST", "/plugins", "plugin_installed", "plugin"),
    _rule("POST", f"/plugins/available/{_ID}/install", "plugin_installed", "plugin"),
    _rule("PATCH", f"/plugins/{_ID}", "plugin_changed", "plugin"),
    _rule("POST", f"/plugins/{_ID}/update", "plugin_changed", "plugin"),
    _rule("DELETE", f"/plugins/{_ID}", "plugin_uninstalled", "plugin"),
    _rule("POST", "/secrets", "secret_created", "secret"),
    _rule("PATCH", f"/secrets/{_ID}", "secret_updated", "secret"),
    _rule("POST", f"/secrets/{_ID}/rotate", "secret_rotated", "secret"),
    _rule("DELETE", f"/secrets/{_ID}", "secret_deleted", "secret"),
    _rule("POST", "/datasets/upload", "dataset_imported", "dataset"),
    _rule("DELETE", f"/datasets/{_ID}", "dataset_deleted", "dataset"),
    _rule("POST", "/pipelines/execute", "run_started", "run"),
    _rule("POST", f"/pipelines/executions/{_ID}/rerun", "run_started", "run"),
    _rule("POST", f"/pipelines/executions/{_ID}/stop", "run_stopped", "run"),
    _rule("DELETE", f"/pipelines/executions/{_ID}", "run_deleted", "run"),
    _rule("POST", f"/deployment/execute/{_ID}", "deployment_created", "deployment"),
    _rule("DELETE", f"/deployment/containers/{_ID}", "deployment_deleted", "deployment"),
    _rule("POST", f"/deployment/deployments/{_ID}/stop", "deployment_stopped", "deployment"),
    _rule("POST", f"/deployment/deployments/{_ID}/start", "deployment_started", "deployment"),
    _rule("POST", f"/deployment/deployments/{_ID}/keys", "deployment_key_created", "deployment"),
    _rule("DELETE", f"/deployment/deployments/{_ID}/keys/[^/]+", "deployment_key_revoked", "deployment"),
    _rule("PATCH", f"/deployment/deployments/{_ID}/policy", "deployment_policy_changed", "deployment"),
    _rule("DELETE", f"/model-graphs/{_ID}", "resource_deleted", "model"),
    _rule("DELETE", f"/recipes/{_ID}", "resource_deleted", "recipe"),
    _rule("DELETE", f"/sweeps/{_ID}", "resource_deleted", "sweep"),
    _rule("DELETE", f"/labeling-tasks/{_ID}", "resource_deleted", "labeling_task"),
    _rule("DELETE", f"/models/{_ID}", "resource_deleted", "model"),
    _rule("DELETE", f"/models/{_ID}/versions/(?P<version>[^/]+)", "resource_deleted", "model"),
    _rule("POST", "/comments", "comment_added", "comment"),
    _rule("PATCH", f"/comments/{_ID}", "comment_edited", "comment"),
    _rule("DELETE", f"/comments/{_ID}", "comment_deleted", "comment"),
    _rule("PUT", "/notes/[^/]+/(?P<id>.+)", "note_saved", "note"),
    _rule("PUT", "/notification-settings", "settings_changed", "setting"),
    _rule("POST", f"/model-graphs/{_ID}/comments", "comment_added", "comment"),
    _rule("POST", f"/model-graphs/{_ID}/comments/[^/]+/replies", "comment_added", "comment"),
    _rule("PATCH", f"/model-graphs/{_ID}/comments/[^/]+", "comment_resolved", "comment"),
    _rule("PATCH", f"/projects/{_ID}", "project_updated", "project"),
    _rule("POST", "/bundles/exports", "bundle_exported", "bundle"),
    _rule("POST", f"/bundles/imports/{_ID}/apply", "bundle_imported", "bundle"),
    _rule("POST", "/compute/machines/registrations", "machine_registered", "machine"),
    _rule("PATCH", "/settings/runtime", "settings_changed", "setting"),
    _rule("DELETE", f"/compute/machines/registrations/{_ID}", "machine_revoked", "machine"),
    _rule("GET", f"/compute/machines/{_ID}/workers/[^/]+/log", "machine_log_viewed", "machine"),
    _rule("POST", "/assistant/conversations", "assistant_conversation_started", "assistant"),
    _rule("PATCH", f"/assistant/conversations/[^/]+/proposals/{_ID}", "assistant_proposal_decided", "assistant"),
)


@dataclass(frozen=True)
class AuditMatch:
    """A request matched to its rule: the resource id and project found in the path."""

    rule: AuditRule
    resource_id: str
    project_id: str | None


def match(method: str, path: str) -> AuditMatch | None:
    """The audit rule of a request (path relative to the API prefix), or None when it is not audited."""
    for rule in RULES:
        if rule.method != method:
            continue
        found = rule.pattern.match(path)
        if found:
            groups = found.groupdict()
            return AuditMatch(rule, groups.get("id") or "", groups.get("project"))
    return None


def outcome_for(status_code: int) -> str:
    if status_code < HTTP_OK_BELOW:
        return "success"
    return "denied" if status_code in DENIED_STATUSES else "failed"


_CLIENTS = (("modelwright-sdk/", "SDK"), ("mw/", "CLI"), ("modelwright-cli/", "CLI"))


def client_label(user_agent: str | None) -> str:
    """'web' for browsers, 'SDK 0.4.1' / 'CLI 0.4.1' for our clients, 'api' for anything else."""
    agent = (user_agent or "").strip()
    for prefix, label in _CLIENTS:
        if agent.lower().startswith(prefix):
            version = agent[len(prefix) :].split()[0] if len(agent) > len(prefix) else ""
            return f"{label} {version}".strip()
    return "web" if "mozilla" in agent.lower() else "api"


AUDIT_STATE_KEY = "audit"


def annotate(
    request: Request,
    *,
    action: str | None = None,
    resource_id: str | None = None,
    resource_label: str | None = None,
    summary: str | None = None,
    changes: dict[str, tuple[str | None, str | None]] | None = None,
    context: dict[str, str] | None = None,
) -> None:
    """Add details to the audit event of the current request (recorded by the auth middleware after the response).

    Never pass a secret value: everything here is stored and shown to admins."""
    if action is not None and action not in ACTION_LABELS:
        raise ValueError(f"Unknown audit action {action!r}")
    details: dict[str, Any] = request.scope.setdefault("state", {}).setdefault(AUDIT_STATE_KEY, {})
    for key, value in (
        ("action", action),
        ("resource_id", resource_id),
        ("resource_label", resource_label),
        ("summary", summary),
        ("context", context),
    ):
        if value is not None:
            details[key] = value
    if changes is not None:
        details["changes"] = {name: {"before": b, "after": a} for name, (b, a) in changes.items()}
