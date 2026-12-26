"""What the Compare screen compares for each kind of stage: the kind of run it belongs to and the metrics to line up.

Served inside the stage catalog (``compare`` of each stage), so a new stage declares its metrics in one place and the
screen needs no change. ``source`` says where a value comes from: ``series`` (the last point of the step's metric series
of ``GET /pipelines/executions/{id}/metrics``) or ``report`` (the headline metrics of the step's evaluation report).
A stage with no metric to line up lists none; its runs are still compared by duration and settings.
"""

from __future__ import annotations

from typing import Any

from backend.core.pipeline.engine.run_store import STEP_KINDS

# A training metric is better when lower if its name ends with one of these; otherwise higher is better.
_LOWER_SUFFIXES = ("loss", "rmse", "mae", "mse", "perplexity", "smape", "mase", "recon", "kl", "gap")

_TRAINING = {
    "val_accuracy": "Accuracy",
    "val_macro_f1": "Macro F1",
    "val_loss": "Validation loss",
    "eval_loss": "Eval loss",
    "eval_perplexity": "Eval perplexity",
    "val_rmse": "RMSE",
    "val_r2": "R²",
}


def better(key: str) -> str:
    """``min`` or ``max``: which way a training metric is better."""
    return "min" if key.endswith(_LOWER_SUFFIXES) else "max"


def _rows(labels: dict[str, str], source: str) -> list[dict[str, Any]]:
    return [{"key": k, "label": label, "better": better(k), "source": source} for k, label in labels.items()]


def compare_for(stage_id: str) -> dict[str, Any]:
    """``{"kind": ..., "metrics": [...]}`` of a stage."""
    kind = STEP_KINDS.get(stage_id, "other")
    if kind == "train":
        return {"kind": kind, "metrics": _rows(_TRAINING, "series")}
    if kind == "evaluate":
        from backend.core.engines.ml.evaluation.metrics import METRIC_LABELS

        return {"kind": kind, "metrics": _rows(METRIC_LABELS, "report")}
    return {"kind": kind, "metrics": []}


# A run that does several kinds of work is compared as the kind that matters most: what it trained or evaluated, else
# what it shipped, else the data work.
KIND_PRIORITY = ("train", "evaluate", "optimize", "release", "deploy", "inference", "data", "other")


def primary_kind(kinds: list[str]) -> str:
    """The kind a run is compared as, from its ``run_kinds``."""
    return next((k for k in KIND_PRIORITY if k in kinds), "other")
