"""Notifications read from other tables: deployment alerts and finished rollouts.

Like run notifications they are derived (id ``n_alert_<id>`` / ``n_rollout_<id>``) and only the read mark is stored.
"""

from __future__ import annotations

from typing import Any

PREFIX = "n_"
TEXT_CHARS = 200
SEVERITY = {"critical": "error", "error": "error", "warning": "warning"}
ROLLOUT = {
    "completed": ("rollout_finished", "info", "success", "finished"),
    "rolled_back": ("rollout_rolled_back", "alert", "warning", "was rolled back"),
    "failed": ("rollout_failed", "alert", "error", "failed"),
}


def from_alerts(alerts: list[dict[str, Any]], project_id: str, reads: dict[str, bool]) -> list[dict[str, Any]]:
    """One notification per deployment alert (open or resolved), at the time it started."""
    out = []
    for alert in alerts:
        nid = f"{PREFIX}alert_{alert['alert_id']}"
        resolved = alert["status"] != "open"
        out.append(
            {
                "id": nid,
                "kind": "deployment_alert",
                "category": "alert",
                "severity": "info" if resolved else SEVERITY.get(str(alert["severity"]), "warning"),
                "title": "Deployment alert" + (" resolved" if resolved else ""),
                "text": str(alert["message"])[:TEXT_CHARS],
                "actor": None,
                "target": {"kind": "deployment", "id": alert["deployment_id"], "label": alert["deployment_id"]},
                "project_id": project_id,
                "read": reads.get(nid, False),
                "created_at": alert["started_at"],
            }
        )
    return out


def from_rollouts(rollouts: list[dict[str, Any]], project_id: str, reads: dict[str, bool]) -> list[dict[str, Any]]:
    """One notification per finished rollout (completed, rolled back or failed), at the time it ended."""
    out = []
    for rollout in rollouts:
        spec = ROLLOUT.get(str(rollout["status"]))
        if spec is None or rollout.get("ended_at") is None:
            continue
        kind, category, severity, phrase = spec
        nid = f"{PREFIX}rollout_{rollout['rollout_id']}"
        model = f"{rollout['model_name']} v{rollout['candidate_version']}"
        out.append(
            {
                "id": nid,
                "kind": kind,
                "category": category,
                "severity": severity,
                "title": f"Rollout of {model} {phrase}",
                "text": f"{rollout['strategy']} rollout on {rollout['deployment_id']} {phrase}",
                "actor": None,
                "target": {"kind": "deployment", "id": rollout["deployment_id"], "label": rollout["deployment_id"]},
                "project_id": project_id,
                "read": reads.get(nid, False),
                "created_at": rollout["ended_at"],
            }
        )
    return out


def from_stored(items: list[dict[str, Any]], reads: dict[str, bool]) -> list[dict[str, Any]]:
    """Stored notifications (mentions, replies, new memberships) with the caller's read state and the actor shown."""
    from backend.core.features.workspace.people import actor_ref

    return [
        {
            **{k: v for k, v in item.items() if k not in ("actor_id", "actor_name")},
            "actor": actor_ref(item["actor_id"], item["actor_name"]),
            "read": reads.get(item["id"], False),
        }
        for item in items
    ]
