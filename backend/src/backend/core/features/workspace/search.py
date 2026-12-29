"""Quick-open search of the command palette over one project's runs, saved pipelines, model graphs, datasets and
members, plus the actions it can start. Matching is a case-insensitive substring test on what the row shows."""

from __future__ import annotations

from typing import Any

from backend.core.features.workspace.runs import run_label, run_status

SCOPES = ("all", "actions", "runs", "people")
STATUS_HINTS = {
    "pending": "Queued",
    "running": "Running",
    "paused": "Paused",
    "completed": "Completed",
    "failed": "Failed",
    "cancelled": "Stopped",
    "interrupted": "Interrupted",
}
# Actions that need no object, with the words they are found by.
GENERAL_ACTIONS = (
    ("new_project", "Create a new project", "new project create"),
    ("upload_dataset", "Upload a dataset", "upload dataset data add"),
)


def _hit(needle: str, *texts: str) -> bool:
    return not needle or any(needle in text.lower() for text in texts)


def _actions(needle: str, definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = [
        {
            "id": f"act_run_{d['id']}",
            "kind": "action",
            "label": f'Run pipeline "{d["name"]}"',
            "hint": None,
            "target": None,
            "action": {"action": "run_pipeline", "params": {"pipeline_id": d["id"]}},
        }
        for d in definitions
        if _hit(needle, d["name"], "run pipeline")
    ]
    items += [
        {
            "id": f"act_{action}",
            "kind": "action",
            "label": label,
            "hint": None,
            "target": None,
            "action": {"action": action, "params": {}},
        }
        for action, label, words in GENERAL_ACTIONS
        if _hit(needle, label, words)
    ]
    return items


def _runs(needle: str, runs: list[dict[str, Any]], definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    number_query = needle.lstrip("#")
    items = []
    for run in runs:
        number = run.get("run_number")
        label = run_label(run)
        if number_query and not (_hit(needle, label) or (isinstance(number, int) and str(number) == number_query)):
            continue
        execution_id = str(run.get("execution_id"))
        items.append(
            {
                "id": execution_id,
                "kind": "run",
                "label": label,
                "hint": STATUS_HINTS.get(run_status(run)),
                "target": {
                    "kind": "run",
                    "id": execution_id,
                    "label": f"#{number}" if isinstance(number, int) else label,
                },
                "action": None,
            }
        )
    items += [
        {
            "id": d["id"],
            "kind": "pipeline",
            "label": d["name"],
            "hint": "Pipeline",
            "target": {"kind": "pipeline", "id": d["id"], "label": d["name"]},
            "action": None,
        }
        for d in definitions
        if _hit(needle, d["name"])
    ]
    return items


def search(
    q: str,
    scope: str,
    limit: int,
    *,
    runs: list[dict[str, Any]],
    definitions: list[dict[str, Any]],
    graphs: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
    members: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Grouped results (SearchGroup), groups without a hit left out, ``limit`` items per group."""
    needle = q.strip().lower()
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    if scope in ("all", "actions"):
        groups.append(("actions", "Actions", _actions(needle, definitions)))
    if scope in ("all", "runs"):
        groups.append(("runs", "Runs", _runs(needle, runs, definitions)))
    if scope == "all":
        groups.append(
            (
                "models",
                "Model graphs",
                [
                    {
                        "id": g["id"],
                        "kind": "model_graph",
                        "label": g["name"],
                        "hint": "Model graph",
                        "target": {"kind": "model_graph", "id": g["id"], "label": g["name"]},
                        "action": None,
                    }
                    for g in graphs
                    if _hit(needle, str(g.get("name", "")))
                ],
            )
        )
        groups.append(
            (
                "datasets",
                "Datasets",
                [
                    {
                        "id": d["id"],
                        "kind": "dataset",
                        "label": str(d.get("name")),
                        "hint": d.get("version"),
                        "target": {"kind": "dataset", "id": d["id"], "label": str(d.get("name"))},
                        "action": None,
                    }
                    for d in datasets
                    if _hit(needle, str(d.get("name", "")))
                ],
            )
        )
    if scope in ("all", "people"):
        groups.append(
            (
                "people",
                "People",
                [
                    {
                        "id": m["user_id"],
                        "kind": "person",
                        "label": m["name"],
                        "hint": m.get("role"),
                        "target": None,
                        "action": None,
                    }
                    for m in members
                    if _hit(needle, m["name"], m.get("email") or "")
                ],
            )
        )
    return [{"kind": kind, "label": label, "items": items[:limit]} for kind, label, items in groups if items]
