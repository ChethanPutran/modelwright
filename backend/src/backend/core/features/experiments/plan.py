"""Checks an experiment request and works out what it will run: every arm's pinned graph, settings, size and compute.

All runs share the dataset, the split and the target, so an arm may not change them; the seeds are the experiment's.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.core.engines.ml.tasks import TASKS
from backend.core.engines.model_studio import compute
from backend.core.engines.model_studio.components import scoped_components
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.trainer import OBJECTIVE_SUBMODEL
from backend.core.engines.model_studio.validator import analyze
from backend.core.features.experiments.models import ExperimentError
from backend.core.features.experiments.ports import ExperimentSource
from backend.core.features.training import estimate, recipes
from backend.core.pipeline.engine.compare_metrics import better

logger = logging.getLogger(__name__)

SPLIT_PREFIX = "val_"
# Set by the experiment itself, so neither the base settings nor an arm may name them.
OWN_KEYS = {"seed": "seeds", "data_seed": "data_seed", "model_type": "arms", "resume_from": "arms"}
# What the runs are evaluated on: it must be the same for every arm, or the arms cannot be compared.
SHARED_KEYS = ("validation_split", "target_column", "graph_task", "cv_folds")
MAX_LISTED_ERRORS = 3


def metric_key(name: str) -> str:
    """A metric without its split prefix: ``val_accuracy`` and ``accuracy`` name the same validation metric."""
    return name.strip().removeprefix(SPLIT_PREFIX)


def _settings(values: dict[str, Any], where: str) -> dict[str, Any]:
    for key, instead in OWN_KEYS.items():
        if key in values:
            raise ExperimentError(f"{where} sets {key}, which the experiment decides itself (see {instead})")
    try:
        return recipes.validate_settings(values)
    except recipes.RecipeError as exc:
        raise ExperimentError(f"{where}: {exc}") from exc


def _check_metric(metric: str, packages: list[ModelPackage]) -> None:
    known = {m for name in TASKS for m in TASKS.get(name).metrics}
    # An objective graph may log metrics under names of its own; only its training knows them.
    if metric in known or any(OBJECTIVE_SUBMODEL in p.submodels for p in packages):
        return
    raise ExperimentError(f"No task reports the metric '{metric}'; use one of {', '.join(sorted(known))}")


def _arm(
    arm: dict[str, Any], base: dict[str, Any], samples: int | None, source: ExperimentSource, project_id: str
) -> tuple[dict[str, Any], ModelPackage]:
    from backend.core.engines.ml.training.config import TrainingConfig

    label = arm["label"]
    if held := sorted(set(arm["settings"]) & set(SHARED_KEYS)):
        raise ExperimentError(
            f"Arm '{label}' changes {', '.join(held)}: its runs would be evaluated differently from the others. "
            "Put it in base_settings"
        )
    _settings(arm["settings"], f"Arm '{label}'")
    settings = _settings({**base, **arm["settings"]}, f"Arm '{label}'")
    graph = source.graph(arm["model_graph"], arm["graph_revision"], project_id)
    package = ModelPackage.model_validate(graph.package)
    with scoped_components(graph.library):
        analysis = analyze(package)
    if analysis.errors:
        listed = "; ".join(f"{d.code} {d.message}" for d in analysis.errors[:MAX_LISTED_ERRORS])
        raise ExperimentError(f"Arm '{label}': the model graph has errors: {listed}")
    full = {**TrainingConfig().model_dump(), **settings}
    steps = estimate.graph_total_steps(full, samples)
    flops = compute.training_flops(analysis, steps * int(full["batch_size"])) if steps else None
    return {
        "label": label,
        "model_graph": arm["model_graph"],
        "graph_revision": graph.revision,
        "settings": arm["settings"],
        "parameters": sum(analysis.param_counts.values()),
        "training_flops": flops,
        "steps": steps,
        "batch_size": int(full["batch_size"]),
    }, package


def plan(body: dict[str, Any], project_id: str, source: ExperimentSource) -> tuple[dict[str, Any], list[ModelPackage]]:
    """The experiment's stored definition and each arm's graph; ``ExperimentError`` says what to change."""
    dataset = source.dataset(body["dataset"], project_id)
    # The training stage caps a run at max_steps (200 by default); here the epochs decide unless the request says so.
    base = _settings({"max_steps": 0, **dataset.target, **body["base_settings"]}, "base_settings")
    samples = estimate.dataset_samples(dataset.path)
    planned = [_arm(arm, base, samples, source, project_id) for arm in body["arms"]]
    arms, packages = [a for a, _ in planned], [p for _, p in planned]
    metric = metric_key(body["metric"])
    _check_metric(metric, packages)
    return {
        "name": body["name"],
        "dataset": body["dataset"],
        "dataset_path": dataset.path,
        "data_seed": body["data_seed"],
        "seeds": body["seeds"],
        "base_settings": base,
        "metric": metric,
        "direction": "minimize" if better(metric) == "min" else "maximize",
        "baseline": body["baseline"] or arms[0]["label"],
        "arms": arms,
        "parallel_runs": body["parallel_runs"],
    }, packages


def run_pipeline(experiment: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """The one-step training pipeline of a run."""
    arm = next(a for a in experiment["arms"] if a["label"] == run["arm"])
    config = {
        **experiment["base_settings"],
        **arm["settings"],
        "model_type": estimate.GRAPH,
        "model_graph": arm["model_graph"],
        "graph_revision": arm["graph_revision"],
        "dataset_path": experiment["dataset_path"],
        "seed": run["seed"],
        "data_seed": experiment["data_seed"],
    }
    return {
        "name": f"{experiment['name']} · {arm['label']} · seed {run['seed']}",
        "description": f"Experiment {experiment['id']}",
        "nodes": [{"id": "train", "name": "Train", "type": "training", "config": config}],
        "edges": [],
    }


def time_estimate(definition: dict[str, Any], packages: list[ModelPackage]) -> dict[str, Any]:
    """``ExperimentEstimate``: how long the runs take, from timing a few training steps of each arm on this server."""
    arms, total = [], 0.0
    known = True
    for arm, package in zip(definition["arms"], packages, strict=True):
        step = (
            compute.step_seconds(package, arm["batch_size"], arm["training_flops"], arm["steps"])
            if arm["steps"]
            else None
        )
        seconds = None if step is None else step * arm["steps"]
        known = known and seconds is not None
        total += seconds or 0.0
        arms.append(
            {
                "label": arm["label"],
                "parameters": arm["parameters"],
                "steps": arm["steps"],
                "training_flops": arm["training_flops"],
                "seconds_per_run": None if seconds is None else round(seconds, 1),
            }
        )
    seeds = len(definition["seeds"])
    return {
        "runs": len(arms) * seeds,
        "seconds": round(total * seeds / definition["parallel_runs"], 1) if known else None,
        "device": compute.device_name(),
        "arms": arms,
    }
