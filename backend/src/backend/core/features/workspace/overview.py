"""The project Overview and its activity feed, computed from the project's runs, datasets and graphs.

Every figure comes from a store: runs (run store), datasets (dataset store), model graphs (graph store) and the
project record (identity store). What the platform does not record (GPU hours, the model registry, deployments per
project) is returned as null rather than estimated (ISS-0102).
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any

from backend.core.features.workspace.runs import duration_seconds, parse_time, run_label, run_metric, run_status

RECENT_RUNS = 5
# Long label of each headline metric (core/pipeline/engine/metric_series.HEADLINE_METRICS) and its direction.
METRIC_LABELS = {
    "val_accuracy": "Validation accuracy",
    "val_r2": "Validation R²",
    "val_perplexity": "Validation perplexity",
    "val_loss": "Validation loss",
    "train_loss": "Training loss",
}
LOWER_IS_BETTER = {"val_perplexity", "val_loss", "train_loss"}


def _better(name: str, a: float, b: float) -> bool:
    return a < b if name in LOWER_IS_BETTER else a > b


def headline_name(runs: list[dict[str, Any]], wanted: str | None) -> str | None:
    """The metric to chart: the asked one, else the headline metric most of the project's runs report."""
    if wanted:
        return wanted
    names = Counter(m["name"] for m in (run_metric(r) for r in runs) if m)
    return names.most_common(1)[0][0] if names else None


def _numbered(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs with a run number, oldest first."""
    return sorted((r for r in runs if isinstance(r.get("run_number"), int)), key=lambda r: r["run_number"])


def metric_series(runs: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """One point per run whose headline metric is ``name``, oldest first."""
    points = []
    for run in _numbered(runs):
        metric = run_metric(run)
        if metric and metric["name"] == name:
            points.append(
                {"run_number": run["run_number"], "execution_id": str(run["execution_id"]), "value": metric["value"]}
            )
    return points


def best_metric(series: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """The best point, and how much it improved on the best before it."""
    best: dict[str, Any] | None = None
    previous: dict[str, Any] | None = None
    for point in series:
        if best is None or _better(name, point["value"], best["value"]):
            previous, best = best, point
    if best is None:
        return None
    label = METRIC_LABELS.get(name, name)
    return {
        "name": name,
        "label": f"Best {label[:1].lower()}{label[1:]}",  # "Best validation R²": only the first word is lowered
        "value": best["value"],
        "run_number": best["run_number"],
        "execution_id": best["execution_id"],
        "delta": round(best["value"] - previous["value"], 6) if previous else None,
        "delta_vs_run_number": previous["run_number"] if previous else None,
    }


def run_counts(runs: list[dict[str, Any]]) -> dict[str, int]:
    statuses = Counter(run_status(r) for r in runs)
    return {
        "total": len(runs),
        "completed": statuses["completed"],
        "running": statuses["running"] + statuses["paused"],
        "failed": statuses["failed"],
    }


def recent_runs(runs: list[dict[str, Any]], name: str | None, now: datetime | None = None) -> list[dict[str, Any]]:
    """The newest numbered runs (up to RECENT_RUNS), newest first, with their value of the charted metric."""
    out = []
    for run in reversed(_numbered(runs)[-RECENT_RUNS:]):
        metric = run_metric(run)
        out.append(
            {
                "run_number": run["run_number"],
                "execution_id": str(run["execution_id"]),
                "pipeline_name": str(run.get("pipeline_name") or "Pipeline"),
                "status": run_status(run),
                "metric_value": metric["value"] if metric and metric["name"] == name else None,
                "duration_seconds": duration_seconds(run, now),
            }
        )
    return out


# Labels of the evaluation metrics a production model card shows (the registry's version metrics).
MODEL_METRIC_LABELS = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "r2": "R²", "mae": "MAE", "perplexity": "Perplexity"}
# Deployment status (core/features/deployment/deployments.py) -> the Overview's health.
DEPLOYMENT_HEALTH = {"healthy": "healthy", "degraded": "degraded", "stopped": "down", "failed": "down"}


def model_counts(models: list[dict[str, Any]]) -> dict[str, int]:
    """Registered models and how many have a production version (ModelCounts)."""
    return {"registered": len(models), "in_production": sum(1 for m in models if m.get("production_version"))}


def production_card(
    detail: dict[str, Any], deployment: dict[str, Any] | None, traffic: dict[str, Any] | None
) -> dict[str, Any]:
    """The ProductionModelCard of a production version (the registry's version detail) and its first deployment."""
    summary = detail["summary"]
    metrics = [
        {"name": name, "label": MODEL_METRIC_LABELS.get(name, name), "value": float(value)}
        for name, value in (summary.get("metrics") or {}).items()
    ]
    health = None
    if deployment is not None:
        health = {
            "deployment_id": deployment["deployment_id"],
            "health": DEPLOYMENT_HEALTH.get(str(deployment.get("status")), "unknown"),
            "replicas": int(deployment.get("replicas_ready") or 0),
            "requests_24h": (traffic or {}).get("requests"),
        }
    report = detail.get("evaluation_report_id")
    return {
        "model_version": summary,
        "metrics": metrics,
        "deployment": health,
        "evaluation_report_uri": f"/evaluation/{report}" if report else None,
    }


def project_overview(
    runs: list[dict[str, Any]],
    artifact_count: int,
    storage_bytes: int,
    metric: str | None,
    models: dict[str, int] | None = None,
    production_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The Overview's KPI tiles, metric chart and recent runs (ProjectOverview)."""
    from backend.core.pipeline.engine.metric_series import HEADLINE_METRICS

    name = headline_name(runs, metric)
    series = metric_series(runs, name) if name else []
    short = dict(HEADLINE_METRICS).get(name or "")
    return {
        "runs": run_counts(runs),
        "best_metric": best_metric(series, name) if name else None,
        "metric_series": series,
        "models": models,
        "gpu_hours_month": None,
        "gpu_hours_budget": None,
        "storage_bytes": storage_bytes,
        "artifact_count": artifact_count,
        "production_model": production_model,
        "recent_runs": recent_runs(runs, name),
        "metric_label": METRIC_LABELS.get(name, name) if name else None,
        "metric_short_label": short.capitalize() if short else name,
    }


def _event(
    event_id: str, verb: str, text: str, created_at: datetime, target: dict[str, str] | None = None
) -> dict[str, Any]:
    return {"id": event_id, "actor": None, "verb": verb, "text": text, "target": target, "created_at": created_at}


def activity(
    project: dict[str, Any] | None,
    runs: list[dict[str, Any]],
    datasets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Activity events, newest first: runs started, finished and failed, datasets uploaded and the project made.

    Runs and uploads do not record who started them yet, so ``actor`` is null (ISS-0103)."""
    events: list[dict[str, Any]] = []
    for run in runs:
        execution_id = str(run.get("execution_id"))
        label = run_label(run)
        number = run.get("run_number")
        target = {"kind": "run", "id": execution_id, "label": f"#{number}" if isinstance(number, int) else label}
        started = parse_time(run.get("started_at"))
        if started:
            events.append(_event(f"ev_run_{execution_id}_started", "run_started", f"{label} started", started, target))
        ended = parse_time(run.get("ended_at"))
        status = run_status(run)
        if ended and status in ("completed", "failed"):
            verb = "run_finished" if status == "completed" else "run_failed"
            text = f"{label} finished" if status == "completed" else f"{label} failed"
            events.append(_event(f"ev_run_{execution_id}_{status}", verb, text, ended, target))
    for dataset in datasets:
        created = dataset.get("created_at")
        if isinstance(created, (int, float)):
            name = str(dataset.get("name") or dataset.get("id"))
            version = dataset.get("version")
            events.append(
                _event(
                    f"ev_dataset_{dataset.get('id')}",
                    "dataset_uploaded",
                    f"Dataset {name} uploaded" + (f" ({version})" if version else ""),
                    datetime.fromtimestamp(created, UTC),
                    {"kind": "dataset", "id": str(dataset.get("id")), "label": name},
                )
            )
    created_at = parse_time((project or {}).get("created_at"))
    if project and created_at:
        events.append(
            _event(f"ev_project_{project['id']}", "project_created", f"Project {project['name']} created", created_at)
        )
    events.sort(key=lambda e: (e["created_at"], e["id"]), reverse=True)
    return events


def comment_events(comments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``comment_added`` events of the project's live comments and replies."""
    from backend.core.features.workspace.people import actor_ref

    out = []
    for c in comments:
        if c["deleted"]:
            continue
        label = c["target_label"] or c["target_id"]
        who = c["author_name"] or c["author_id"]
        verb = "replied on" if c["parent_id"] else "commented on"
        event = _event(
            f"ev_comment_{c['id']}",
            "comment_added",
            f"{who} {verb} {label}",
            c["created_at"],
            {"kind": c["target_kind"], "id": c["target_id"], "label": label},
        )
        out.append({**event, "actor": actor_ref(c["author_id"], c["author_name"])})
    return out


def promotion_events(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``model_promoted`` events: registry versions made by promoting a training checkpoint (ISS-0137)."""
    from backend.core.features.checkpoints.promote import promoted_from
    from backend.core.features.workspace.people import actor_ref

    out = []
    for model in models:
        name = str(model["name"])
        for version in model.get("versions") or []:
            source = promoted_from(str(version.get("model_uri") or ""))
            if source is None:
                continue
            label = f"{name} v{version['version']}"
            run = (version.get("execution_id") or source["execution_id"])[:8]
            event = _event(
                f"ev_promoted_{name}_{version['version']}",
                "model_promoted",
                f"Checkpoint {source['checkpoint_id']} of run {run} promoted to {label}",
                version["created_at"],
                {"kind": "model_version", "id": f"{name}:{version['version']}", "label": label},
            )
            out.append({**event, "actor": actor_ref(version.get("created_by"), None)})
    return out


def page(events: list[dict[str, Any]], limit: int, cursor: str | None) -> dict[str, Any]:
    """One page of events; the cursor is the id of the last event of the previous page."""
    start = 0
    if cursor:
        ids = [e["id"] for e in events]
        start = ids.index(cursor) + 1 if cursor in ids else len(events)
    items = events[start : start + limit]
    more = start + limit < len(events)
    return {"items": items, "next_cursor": items[-1]["id"] if more and items else None}
