"""Sweeps and trials as the ``Sweep`` and ``SweepTrial`` contracts: counts, best trial, compute hours and ETA are
derived from the trial rows.

- **best:** the completed trial with the best objective (pruned and running trials' values are partial).
- **compute_hours:** wall-clock hours the trials' runs took (or have taken so far), summed.
- **eta_seconds:** for a running sweep with a finished trial, the mean trial duration times the rounds of
  ``parallel_trials`` still to run; null otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from backend.core.features.sweeps.models import FINISHED_TRIAL, LIVE_TRIAL, SweepStatus, TrialStatus
from backend.core.pipeline.engine.run_insights import METRIC_LABELS

SECONDS_PER_HOUR = 3600
SPLIT_PREFIXES = ("val_", "train_")


def objective_view(objective: dict[str, Any]) -> dict[str, Any]:
    """The objective with its labels ('Val accuracy', and 'accuracy' without the split)."""
    metric = str(objective["metric"])
    label = METRIC_LABELS.get(metric, metric)
    bare = next((metric.removeprefix(p) for p in SPLIT_PREFIXES if metric.startswith(p)), metric)
    return {
        "metric": metric,
        "direction": objective["direction"],
        "label": label,
        "short_label": label,
        "metric_label": bare.replace("_", " "),
    }


def _seconds(trial: dict[str, Any], now: datetime) -> float:
    if trial["started_at"] is None:
        return 0.0
    return max(0.0, ((trial["ended_at"] or now) - trial["started_at"]).total_seconds())


def best_trial(sweep: dict[str, Any], trials: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The completed trial with the best objective value."""
    scored = [t for t in trials if t["status"] == TrialStatus.COMPLETED and t["objective_value"] is not None]
    if not scored:
        return None
    pick = max if sweep["objective"]["direction"] == "maximize" else min
    return pick(scored, key=lambda t: float(t["objective_value"]))


def _eta(sweep: dict[str, Any], trials: list[dict[str, Any]], now: datetime) -> int | None:
    if sweep["status"] != SweepStatus.RUNNING:
        return None
    finished = [t for t in trials if t["status"] in FINISHED_TRIAL and t["started_at"] and t["ended_at"]]
    if not finished:
        return None
    mean = sum(_seconds(t, now) for t in finished) / len(finished)
    remaining = max(0, sweep["max_trials"] - sum(1 for t in trials if t["status"] in FINISHED_TRIAL))
    return round(math.ceil(remaining / max(1, sweep["parallel_trials"])) * mean)


def sweep_view(
    sweep: dict[str, Any], trials: list[dict[str, Any]], label_of: Callable[[str], str | None]
) -> dict[str, Any]:
    """``Sweep`` of a stored sweep and its trials; ``label_of`` names a training setting."""
    now = datetime.now(UTC)
    best = best_trial(sweep, trials)

    def count(*states: TrialStatus) -> int:
        return sum(1 for t in trials if t["status"] in states)

    return {
        "id": sweep["id"],
        "name": sweep["name"],
        "recipe_id": sweep["recipe_id"],
        "pipeline_id": sweep.get("pipeline_id"),
        "pipeline_revision": sweep.get("pipeline_revision"),
        "status": sweep["status"],
        "strategy": sweep["strategy"],
        "objective": objective_view(sweep["objective"]),
        "max_trials": sweep["max_trials"],
        "parallel_trials": sweep["parallel_trials"],
        "search_space": [{**p, "label": label_of(p["key"]) or p["key"]} for p in sweep["search_space"]],
        "pruner": sweep["pruner"],
        "trials_completed": count(TrialStatus.COMPLETED),
        "trials_running": count(*LIVE_TRIAL),
        "trials_pruned": count(TrialStatus.PRUNED),
        "trials_failed": count(TrialStatus.FAILED),
        "best": {"trial_number": best["number"], "value": best["objective_value"], "params": best["params"]}
        if best
        else None,
        "compute_hours": round(sum(_seconds(t, now) for t in trials) / SECONDS_PER_HOUR, 2),
        "eta_seconds": _eta(sweep, trials, now),
        "created_at": sweep["created_at"],
        "table_trials": None,
    }


def trial_view(trial: dict[str, Any]) -> dict[str, Any]:
    """``SweepTrial`` of a stored trial."""
    return {
        name: trial[name]
        for name in (
            "number",
            "status",
            "params",
            "epochs_completed",
            "epochs_total",
            "objective_value",
            "execution_id",
            "started_at",
            "ended_at",
        )
    }
