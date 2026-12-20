"""The kinds of notification the platform emits, for the per-user settings (ISS-0291).

One list: the Notification contract's ``kind`` values come from the code that emits them, and this catalog says how each
is shown on the settings screen (label, group, what it means). A user turns kinds off; everything else stays on, so a
kind added later reaches everyone until they choose otherwise. The choice is stored per user (``user_preferences``) and
applied when notifications are read, for stored and derived ones alike.
"""

from __future__ import annotations

from typing import Any

# kind -> (group, label, description)
_CATALOG: dict[str, tuple[str, str, str]] = {
    "mention": ("Conversations", "Mentions", "Someone mentions you in a comment"),
    "comment_reply": ("Conversations", "Replies", "Someone replies to your comment"),
    "added_to_project": ("Team", "Added to a project", "You are added to a project"),
    "run_finished": ("Runs", "Run finished", "A pipeline run completes"),
    "run_failed": ("Runs", "Run failed", "A pipeline run fails"),
    "run_stopped": ("Runs", "Run stopped", "A run is stopped before it finishes"),
    "run_interrupted": ("Runs", "Run interrupted", "A run is cut short by a server restart"),
    "sweep_finished": ("Sweeps", "Sweep finished", "A hyperparameter sweep completes"),
    "sweep_failed": ("Sweeps", "Sweep failed", "A hyperparameter sweep fails"),
    "import_finished": ("Imports", "Import finished", "A Hugging Face or data import completes"),
    "import_failed": ("Imports", "Import failed", "A Hugging Face or data import fails"),
    "deployment_unhealthy": ("Deployments", "Deployment unhealthy", "A deployment loses replicas or stops responding"),
    "deployment_alert": ("Deployments", "Deployment alerts", "A monitoring alert opens or resolves on a deployment"),
    "rollout_finished": ("Deployments", "Rollout finished", "A rollout completes"),
    "rollout_rolled_back": ("Deployments", "Rollout rolled back", "A rollout is rolled back"),
    "rollout_failed": ("Deployments", "Rollout failed", "A rollout fails"),
    "automation_finished": ("Automations", "Automation finished", "An automation with a notify action finishes"),
    "automation_failed": ("Automations", "Automation failed", "An automation with a notify action fails"),
    "secret_rotation_due": ("Secrets", "Secret rotation due", "A secret is due or overdue for rotation"),
}
KINDS: tuple[str, ...] = tuple(_CATALOG)


def options(disabled: list[str] | set[str]) -> list[dict[str, Any]]:
    """The settings the screen renders: every kind with its group, label, description and whether it is on."""
    off = set(disabled)
    return [
        {"kind": kind, "group": group, "label": label, "description": text, "enabled": kind not in off}
        for kind, (group, label, text) in _CATALOG.items()
    ]


def unknown(kinds: list[str]) -> list[str]:
    return sorted(set(kinds) - set(_CATALOG))


def without_disabled(items: list[dict[str, Any]], disabled: list[str] | set[str]) -> list[dict[str, Any]]:
    """The notifications of the kinds the user still receives."""
    off = set(disabled)
    return [n for n in items if n["kind"] not in off] if off else items
