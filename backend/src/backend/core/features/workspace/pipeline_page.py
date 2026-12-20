"""What belongs to one saved pipeline (D22 §7.2): its revisions, the recipes its steps name, its runs, the sweeps of
those recipes, the automations that start or watch it, and what its newest run produced. Pure functions over records
the route already read, so the page is one answer and the logic is testable without a server."""

from __future__ import annotations

from typing import Any

from backend.core.features.workspace.runs import run_status

RUNS_SHOWN = 15


def _settings(node: dict[str, Any]) -> dict[str, Any]:
    found = node.get("settings") if isinstance(node.get("settings"), dict) else node.get("config")
    return found if isinstance(found, dict) else {}


def recipes_of(document: dict[str, Any], recipes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The recipes the document's steps name, with the revision each pins (``latest`` when none)."""
    names = {r["id"]: r.get("name") for r in recipes}
    found: list[dict[str, Any]] = []
    for node in document.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        settings = _settings(node)
        recipe_id = settings.get("recipe")
        if recipe_id:
            found.append(
                {
                    "id": str(recipe_id),
                    "name": names.get(recipe_id),
                    "pinned_revision": str(settings.get("recipe_revision") or "latest"),
                    "node": node.get("id"),
                    "node_name": node.get("name"),
                }
            )
    return found


def automations_of(pipeline_id: str, automations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Automations whose trigger, conditions or actions name the pipeline."""

    def names(item: Any) -> bool:
        config = item.get("config") if isinstance(item, dict) else None
        return isinstance(config, dict) and config.get("pipeline_id") == pipeline_id

    return [
        {
            "id": a["id"],
            "name": a.get("name"),
            "enabled": a.get("enabled"),
            "last_fired_at": a.get("last_fired_at"),
        }
        for a in automations
        if names(a.get("trigger"))
        or any(names(c) for c in a.get("conditions") or [])
        or any(names(c) for c in a.get("actions") or [])
    ]


def runs_of(pipeline_id: str, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest runs of the pipeline with the revision and recipe each ran with."""
    own = [r for r in runs if r.get("pipeline_id") == pipeline_id][:RUNS_SHOWN]
    return [
        {
            "execution_id": str(r.get("execution_id")),
            "run_number": r.get("run_number"),
            "status": run_status(r),
            "started_at": r.get("started_at"),
            "pipeline_revision": r.get("pipeline_revision"),
            "recipe": r.get("recipe_binding"),
        }
        for r in own
    ]


def artifacts_of(run: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The paths the run's steps wrote, one entry per distinct path, in step order."""
    seen: set[str] = set()
    found: list[dict[str, Any]] = []
    for step in (run or {}).get("steps") or []:
        for kind, value in (step.get("outputs") or {}).items():
            if isinstance(value, str) and value.startswith("/") and value not in seen:
                seen.add(value)
                found.append({"uri": value, "kind": kind, "step": step.get("name")})
    return found


def build_overview(
    saved: dict[str, Any],
    revisions: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    sweeps: list[dict[str, Any]],
    automations: list[dict[str, Any]],
) -> dict[str, Any]:
    used = recipes_of(saved["document"], recipes)
    recipe_ids = {r["id"] for r in used}
    own_runs = [r for r in runs if r.get("pipeline_id") == saved["id"]]
    return {
        "id": saved["id"],
        "name": saved["name"],
        "revision": saved["revision"],
        "nodes": [
            {"id": n.get("id"), "type": n.get("type"), "name": n.get("name")}
            for n in saved["document"].get("nodes") or []
            if isinstance(n, dict)
        ],
        "revisions": revisions,
        "recipes": used,
        "runs": runs_of(saved["id"], runs),
        "sweeps": [
            {"id": s["id"], "name": s.get("name"), "status": s.get("status"), "recipe_id": s.get("recipe_id")}
            for s in sweeps
            if s.get("recipe_id") in recipe_ids
        ],
        "automations": automations_of(saved["id"], automations),
        "artifacts": artifacts_of(own_runs[0] if own_runs else None),
    }


def pipelines_using(recipe_id: str, definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The saved pipelines with a step that names the recipe: ``{id, name, revision}``."""
    return [
        {"id": d["id"], "name": d["name"], "revision": d["revision"]}
        for d in definitions
        if any(r["id"] == recipe_id for r in recipes_of(d["document"], []))
    ]
