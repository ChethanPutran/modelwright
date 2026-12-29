"""What the evaluation metrics are called, which way is better, and which ones headline each task."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Display names, served with the data so the UI holds no copy (CLAUDE.md: backend-driven UI).
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "weighted_f1": "Weighted F1",
    "loss": "Loss",
    "rmse": "RMSE",
    "mae": "MAE",
    "mse": "MSE",
    "r2": "R²",
    "perplexity": "Perplexity",
    "token_accuracy": "Token accuracy",
    "exact_match": "Exact match",
    "bleu": "BLEU",
    "bleu4": "BLEU-4",
    "cider": "CIDEr",
    "wer": "Word error rate",
    "cer": "Character error rate",
}
HIGHER_IS_BETTER = {
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "r2",
    "token_accuracy",
    "exact_match",
    "bleu",
    "bleu4",
    "cider",
}
HEADLINE_METRICS = {
    "classification": ("accuracy", "macro_f1"),
    "regression": ("rmse", "r2"),
    "language_model": ("exact_match", "wer", "perplexity", "token_accuracy"),
}
TILE_METRICS = {
    "classification": ("accuracy", "macro_f1", "loss"),
    "regression": ("rmse", "mae", "r2"),
    "language_model": ("exact_match", "wer", "cer", "bleu", "bleu4", "cider", "perplexity", "token_accuracy", "loss"),
}
METRIC_DECIMALS = {"loss": 4, "perplexity": 2}
DEFAULT_DECIMALS = 3


# Metrics a plugin adds (D27 §5, kind ``metric``): computed after the built-in ones, on the model's outputs and the
# true targets (torch tensors), for the tasks they name.
@dataclass(frozen=True)
class Metric:
    id: str
    label: str
    tasks: tuple[str, ...]  # "classification", "regression", "forecasting"
    compute: Callable[[Any, Any], float]  # (outputs, targets) -> the score
    higher_is_better: bool = True
    decimals: int = DEFAULT_DECIMALS


PLUGIN_METRICS: dict[str, Metric] = {}


def add_metric(metric: Metric) -> Callable[[], None]:
    """Register a plugin's metric with its label and direction; returns the undo."""
    if metric.id in METRIC_LABELS or metric.id in PLUGIN_METRICS:
        raise ValueError(f"metric {metric.id!r} is already registered")
    PLUGIN_METRICS[metric.id] = metric
    METRIC_LABELS[metric.id] = metric.label
    METRIC_DECIMALS[metric.id] = metric.decimals
    if metric.higher_is_better:
        HIGHER_IS_BETTER.add(metric.id)

    def undo() -> None:
        PLUGIN_METRICS.pop(metric.id, None)
        METRIC_LABELS.pop(metric.id, None)
        METRIC_DECIMALS.pop(metric.id, None)
        HIGHER_IS_BETTER.discard(metric.id)

    return undo


def plugin_metrics(task: str, outputs: Any, targets: Any) -> dict[str, float]:
    """The plugin metrics that apply to ``task``; one that fails is left out and logged, so it cannot fail the run."""
    scores: dict[str, float] = {}
    for metric in list(PLUGIN_METRICS.values()):
        if task not in metric.tasks:
            continue
        try:
            scores[metric.id] = round(float(metric.compute(outputs, targets)), 6)
        except Exception:  # boundary: plugin code may raise anything
            logger.warning("Plugin metric %s failed on a %s evaluation", metric.id, task, exc_info=True)
    return scores
