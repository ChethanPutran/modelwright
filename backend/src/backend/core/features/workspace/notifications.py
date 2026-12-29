"""Notifications derived from the project's runs: one when a run finishes and one when it fails.

Nothing is stored per run notification; the id is derived from the run (``n_<execution id>``), and only whether the
user read it is kept (``WorkspaceStore``). Stopped and interrupted runs, deployment alerts and rollouts are derived
the same way (``core/features/collaboration/derived.py``); mentions, replies and new memberships are stored
(``core/features/collaboration/store.py``).
"""

from __future__ import annotations

from typing import Any

from backend.core.features.workspace.runs import parse_time, run_label, run_metric, run_status

NOTIFICATION_PREFIX = "n_"
FILTERS = ("all", "mentions", "alerts")
ERROR_TEXT_CHARS = 200


def notification_id(execution_id: str) -> str:
    return f"{NOTIFICATION_PREFIX}{execution_id}"


def from_runs(runs: list[dict[str, Any]], project_id: str, reads: dict[str, bool]) -> list[dict[str, Any]]:
    """Notifications for finished and failed runs, newest first, with the user's read state."""
    out = []
    for run in runs:
        status = run_status(run)
        raw = str(run.get("status") or "")
        ended = parse_time(run.get("ended_at")) or (parse_time(run.get("started_at")) if raw == "interrupted" else None)
        if status not in ("completed", "failed", "cancelled", "interrupted") or ended is None:
            continue
        execution_id = str(run.get("execution_id"))
        number = run.get("run_number")
        short = f"#{number}" if isinstance(number, int) else run_label(run)
        label = run_label(run)
        if status == "failed":
            failed = next((s for s in run.get("steps") or [] if s.get("status") == "failed"), None)
            reason = str(run.get("error") or (failed or {}).get("error") or "No error message was recorded")
            where = f"{failed.get('name')}: " if failed and failed.get("name") else ""
            kind, category, severity = "run_failed", "alert", "error"
            title, text = f"Run {short} failed", f"{where}{reason[:ERROR_TEXT_CHARS]}"
        elif status in ("cancelled", "interrupted"):
            interrupted = raw == "interrupted"
            kind, category, severity = ("run_interrupted" if interrupted else "run_stopped"), "alert", "warning"
            title = f"Run {short} " + ("was interrupted" if interrupted else "was stopped")
            text = f"{label} " + ("stopped when the server restarted" if interrupted else "was stopped before it finished")
        else:
            metric = run_metric(run)
            kind, category, severity = "run_finished", "info", "success"
            title = f"Run {short} finished"
            text = f"{label} completed" + (f" · {metric['label']} {metric['value']:.4g}" if metric else "")
        nid = notification_id(execution_id)
        out.append(
            {
                "id": nid,
                "kind": kind,
                "category": category,
                "severity": severity,
                "title": title,
                "text": text,
                "actor": None,
                "target": {"kind": "run", "id": execution_id, "label": short},
                "project_id": project_id,
                "read": reads.get(nid, False),
                "created_at": ended,
            }
        )
    out.sort(key=lambda n: (n["created_at"], n["id"]), reverse=True)
    return out


def from_automation_runs(runs: list[dict[str, Any]], project_id: str, reads: dict[str, bool]) -> list[dict[str, Any]]:
    """Notifications for finished runs of automations with a ``notify`` action (``AutomationStore.notified_runs``)."""
    out = []
    for run in runs:
        failed = run["result"] == "failed"
        nid = f"{NOTIFICATION_PREFIX}{run['id']}"
        target = (
            {"kind": "run", "id": run["execution_id"], "label": run["automation_name"]}
            if run.get("execution_id")
            else {"kind": "automation", "id": run["automation_id"], "label": run["automation_name"]}
        )
        out.append(
            {
                "id": nid,
                "kind": "automation_failed" if failed else "automation_finished",
                "category": "alert" if failed else "info",
                "severity": "error" if failed else "success",
                "title": f"Automation {run['automation_name']}",
                "text": run["result_text"][:ERROR_TEXT_CHARS],
                "actor": None,
                "target": target,
                "project_id": project_id,
                "read": reads.get(nid, False),
                "created_at": run["started_at"],
            }
        )
    return out


def matching(notifications: list[dict[str, Any]], filter_name: str, unread_only: bool = False) -> list[dict[str, Any]]:
    wanted = {"all": None, "mentions": "mention", "alerts": "alert"}[filter_name]
    return [n for n in notifications if (wanted is None or n["category"] == wanted) and not (unread_only and n["read"])]


def counts(notifications: list[dict[str, Any]]) -> dict[str, int]:
    unread = [n for n in notifications if not n["read"]]
    return {
        "unread": len(unread),
        "mentions_unread": sum(1 for n in unread if n["category"] == "mention"),
        "alerts_unread": sum(1 for n in unread if n["category"] == "alert"),
    }
