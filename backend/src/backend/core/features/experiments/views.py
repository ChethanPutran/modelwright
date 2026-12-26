"""An experiment as the ``Experiment`` contract: each arm's means and intervals, the differences to the baseline and the
time left, all derived from the runs that completed."""

from __future__ import annotations

import statistics
from datetime import UTC, datetime
from typing import Any

from backend.core.features.experiments import stats
from backend.core.features.experiments.models import ExperimentStatus, RunStatus

COPIED = ("id", "name", "status", "dataset", "data_seed", "seeds", "base_settings", "metric", "direction", "baseline")


def run_view(run: dict[str, Any], paused: bool) -> dict[str, Any]:
    status = "paused" if paused and run["status"] == RunStatus.RUNNING else run["status"]
    fields = ("arm", "seed", "execution_id", "metrics", "wall_seconds", "error")
    return {**{name: run[name] for name in fields}, "status": status}


def runs_view(experiment: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs arm by arm, in the order of the request."""
    arms = [a["label"] for a in experiment["arms"]]
    ordered = sorted(runs, key=lambda r: (arms.index(r["arm"]), r["number"]))
    return [run_view(r, experiment["status"] == ExperimentStatus.PAUSED) for r in ordered]


def _completed(runs: list[dict[str, Any]], arm: str) -> list[dict[str, Any]]:
    return [r for r in runs if r["arm"] == arm and r["status"] == RunStatus.COMPLETED]


def _arm_view(arm: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    completed = _completed(runs, arm["label"])
    names = list(dict.fromkeys(name for r in completed for name in r["metrics"]))
    times = [r["wall_seconds"] for r in completed if r["wall_seconds"] is not None]
    fields = ("label", "model_graph", "graph_revision", "settings", "parameters", "training_flops")
    return {
        **{name: arm[name] for name in fields},
        "metrics": {n: stats.summarize([r["metrics"][n] for r in completed if n in r["metrics"]]) for n in names},
        "wall_seconds": round(statistics.fmean(times), 1) if times else None,
    }


def _comparisons(experiment: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric, baseline = experiment["metric"], experiment["baseline"]

    def values(arm: str) -> dict[int, float]:
        return {r["seed"]: r["metrics"][metric] for r in _completed(runs, arm) if metric in r["metrics"]}

    out = []
    for arm in (a["label"] for a in experiment["arms"]):
        if arm != baseline and (found := stats.compare(values(arm), values(baseline))) is not None:
            out.append({"arm": arm, "baseline": baseline, **found})
    return out


def _eta(experiment: dict[str, Any], runs: list[dict[str, Any]], now: datetime) -> int | None:
    """Mean time of the arm's completed runs (of all completed runs for an arm without one) for every run left."""
    if experiment["status"] != ExperimentStatus.RUNNING:
        return None

    def seconds(done: list[dict[str, Any]]) -> list[float]:
        return [(r["ended_at"] - r["started_at"]).total_seconds() for r in done if r["ended_at"] and r["started_at"]]

    overall = seconds([r for r in runs if r["status"] == RunStatus.COMPLETED])
    if not overall:
        return None
    left = 0.0
    for run in runs:
        if run["status"] not in (RunStatus.QUEUED, RunStatus.RUNNING):
            continue
        expected = statistics.fmean(seconds(_completed(runs, run["arm"])) or overall)
        spent = (now - run["started_at"]).total_seconds() if run["started_at"] else 0.0
        left += max(0.0, expected - spent)
    return round(left / int(experiment["parallel_runs"]))


def experiment_view(experiment: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **{name: experiment[name] for name in COPIED},
        "parallel_runs": experiment["parallel_runs"],
        "arms": [_arm_view(arm, runs) for arm in experiment["arms"]],
        "comparisons": _comparisons(experiment, runs),
        "runs": runs_view(experiment, runs),
        "eta_seconds": _eta(experiment, runs, datetime.now(UTC)),
        "created_at": experiment["created_at"],
        "ended_at": experiment["ended_at"],
    }


def summary_view(experiment: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = experiment["baseline"]
    others = [a["label"] for a in experiment["arms"] if a["label"] != baseline]
    return {
        **{name: experiment[name] for name in ("id", "name", "status", "metric", "created_at")},
        "arms": [baseline, *others],
        "runs_completed": sum(1 for r in runs if r["status"] == RunStatus.COMPLETED),
        "runs_total": len(runs),
    }
