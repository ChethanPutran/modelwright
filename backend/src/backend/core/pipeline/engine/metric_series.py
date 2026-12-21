"""A bounded per-step series of training metrics, for the live loss charts in the Runs tab.

Handlers report metrics in different shapes. The LM trainer sends ``{"step", "max_steps", "last": {"loss",
"eval_loss", "eval_perplexity", ...}}`` and the graph trainer sends ``{"step", "train_loss", "val_loss",
"val_accuracy" | "val_r2", ...}``. ``metric_point`` maps both onto one vocabulary (``CANONICAL``) keyed by
``step``; reports without a step or without a chartable value are ignored.
"""

from __future__ import annotations

from typing import Any

METRIC_SERIES_KEY = "metric_series"  # job.metadata key
MAX_POINTS = 400  # past this, every other point is dropped (the series keeps its shape and the latest point)

CANONICAL = {
    "loss": "train_loss",
    "train_loss": "train_loss",
    "eval_loss": "val_loss",
    "val_loss": "val_loss",
    "val_accuracy": "val_accuracy",
    "val_macro_f1": "val_macro_f1",
    "val_r2": "val_r2",
    "eval_perplexity": "val_perplexity",
    "learning_rate": "learning_rate",
    "epoch": "epoch",
}
CONTEXT_KEYS = {"learning_rate", "epoch"}  # kept on a point, but not enough to make one


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def metric_point(metrics: dict[str, Any] | None) -> dict[str, float] | None:
    """The chartable part of one progress report, or None."""
    if not metrics:
        return None
    flat = {**metrics, **(metrics.get("last") or {})} if isinstance(metrics.get("last"), dict) else dict(metrics)
    step = _number(flat.get("step"))
    if step is None:
        return None
    point: dict[str, float] = {"step": step}
    for key, name in CANONICAL.items():
        value = _number(flat.get(key))
        if value is not None and name not in point:
            point[name] = value
    return point if set(point) - CONTEXT_KEYS - {"step"} else None


def append_point(series: list[dict[str, float]], point: dict[str, float], max_points: int = MAX_POINTS) -> None:
    """Add ``point``; a point at the same step as the last one is merged into it."""
    if series and series[-1]["step"] == point["step"]:
        series[-1].update(point)
        return
    series.append(point)
    if len(series) > max_points:
        latest = series[-1]
        series[:] = series[::2]
        if series[-1] is not latest:
            series.append(latest)


# The one figure a run list shows per run, in order of preference, with its short display name ("acc 0.851").
HEADLINE_METRICS = (
    ("val_accuracy", "acc"),
    ("val_r2", "R²"),
    ("val_perplexity", "ppl"),
    ("val_loss", "val loss"),
    ("train_loss", "loss"),
)


def headline_metric(steps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """``{"name", "label", "value"}`` of a run's headline metric: the latest value, in the last step that charted
    one, of the first ``HEADLINE_METRICS`` name it reported; None when no step charted a metric."""
    for step in reversed(steps):
        series = [p for p in step.get(METRIC_SERIES_KEY) or [] if isinstance(p, dict)]
        for name, label in HEADLINE_METRICS:
            values = [p[name] for p in series if _number(p.get(name)) is not None]
            if values:
                return {"name": name, "label": label, "value": values[-1]}
    return None
