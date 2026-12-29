"""Runs that trained a model graph, read from stored run snapshots (GET /model-graphs/{id}/runs, d21 GraphDiff).

A training step trained a graph when its settings name it: ``model_graph`` plus ``graph_revision`` (the training
handler records the revision it loaded), or a pinned ``graph_artifact`` (``mg_..@sha256:..``) from a Model Graph step.
Runs whose training step recorded no revision (saved before the handler did) are left out: the revision they trained
cannot be known.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from backend.core.engines.model_studio.pin import parse_graph_ref

TRAINING_STEP_TYPE = "model_training"
DATASET_INPUT = "dataset_config.dataset_path"
# Settings that say which graph and where to write, not how it is trained: left out of the recipe hash so the same
# recipe on two revisions hashes the same.
NOT_RECIPE = ("model_graph", "graph_revision", "graph_artifact", "output_model_path", "resume_from")


def _trained_revision(settings: dict[str, Any]) -> tuple[str, str]:
    artifact = settings.get("graph_artifact")
    if isinstance(artifact, str) and artifact:
        return parse_graph_ref(artifact)
    return str(settings.get("model_graph") or ""), str(settings.get("graph_revision") or "")


def _recipe_hash(settings: dict[str, Any]) -> str:
    recipe = {k: v for k, v in settings.items() if k not in NOT_RECIPE}
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def _last_metrics(series: list[dict[str, Any]]) -> dict[str, float]:
    """The last reported value of each metric of the step."""
    latest: dict[str, float] = {}
    for point in series:
        for name, value in point.items():
            if name != "step" and isinstance(value, (int, float)) and not isinstance(value, bool):
                latest[name] = float(value)
    return latest


def graph_runs(snapshots: list[dict[str, Any]], graph_id: str, revision: str | None = None) -> list[dict[str, Any]]:
    """One entry per training step of ``graph_id`` (optionally one revision) in the given run snapshots."""
    runs = []
    for run in snapshots:
        for step in run.get("steps") or []:
            if step.get("type") != TRAINING_STEP_TYPE:
                continue
            settings = step.get("settings") or {}
            trained_graph, trained_revision = _trained_revision(settings)
            if trained_graph != graph_id or not trained_revision:
                continue
            if revision and trained_revision != revision:
                continue
            number = run.get("run_number")
            # Wired from an earlier step, or named by path in the settings (then only its hash entry holds it, ISS-0673).
            hashed = (step.get("input_hashes") or {}).get(DATASET_INPUT) or {}
            dataset = (step.get("resolved_inputs") or {}).get(DATASET_INPUT) or hashed.get("path")
            runs.append(
                {
                    "execution_id": str(run.get("execution_id")),
                    "name": f"Run #{number}" if isinstance(number, int) else str(run.get("pipeline_name") or "Run"),
                    "revision": trained_revision,
                    "status": str(run.get("status") or ""),
                    "started_at": run.get("started_at"),
                    "dataset": dataset if isinstance(dataset, str) else None,
                    "recipe_hash": _recipe_hash(settings),
                    "metrics": _last_metrics(step.get("metric_series") or []),
                }
            )
    return runs
