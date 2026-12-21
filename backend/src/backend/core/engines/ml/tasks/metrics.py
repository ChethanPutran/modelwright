"""Metrics shared by every task that predicts a class or a number, on torch tensors (any modality)."""

from __future__ import annotations

from typing import Any

import numpy as np


def classification_scores(pred: Any, y: Any, classes: list[str]) -> tuple[dict[str, float], dict[str, Any], Any]:
    """Accuracy and the macro and weighted precision, recall and F1 of predicted class indices against true ones.

    Returns (scores, per-class precision/recall/F1/support, the confusion matrix ``[true, predicted]``). Macro averages
    skip classes with no true samples; the weighted F1 weighs each class by its support.
    """
    import torch

    n = len(classes)
    pred, y = pred.cpu(), y.cpu()
    confusion = torch.zeros(n, n, dtype=torch.long)
    confusion.index_put_((y, pred), torch.ones_like(y), accumulate=True)
    per_class: dict[str, Any] = {}
    present: list[tuple[float, float, float, int]] = []
    for i, name in enumerate(classes):
        tp = int(confusion[i, i])
        predicted, actual = int(confusion[:, i].sum()), int(confusion[i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": actual,
        }
        if actual:
            present.append((precision, recall, f1, actual))
    count, total = max(1, len(present)), max(1, sum(p[3] for p in present))
    scores = {
        "accuracy": float((pred == y).float().mean()) if len(y) else 0.0,
        "macro_precision": sum(p[0] for p in present) / count,
        "macro_recall": sum(p[1] for p in present) / count,
        "macro_f1": sum(p[2] for p in present) / count,
        "weighted_f1": sum(p[2] * p[3] for p in present) / total,
    }
    return scores, per_class, confusion


def classification_metrics(logits: Any, y: Any, classes: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    loss = float(torch.nn.functional.cross_entropy(logits, y))
    scores, per_class, confusion = classification_scores(logits.argmax(dim=-1), y, classes)
    metrics = {"loss": round(loss, 5), **{k: round(v, 4) for k, v in scores.items()}}
    return metrics, {"per_class": per_class, "confusion_matrix": {"labels": classes, "matrix": confusion.tolist()}}


def _aligned(out: Any, y: Any) -> Any:
    """The model's outputs shaped like the targets: ``[N]`` for one target, ``[N, H]`` for H (multi-step) targets."""
    return out.reshape(len(out), -1)[:, 0] if y.dim() == 1 else out.reshape(y.shape)


def regression_metrics(out: Any, y: Any) -> dict[str, Any]:
    """MSE, RMSE, MAE and R²; with several target columns, pooled over every column."""
    pred = _aligned(out, y)
    err = pred - y
    mse = float((err**2).mean())
    var = float(((y - y.mean()) ** 2).mean())
    return {
        "loss": round(mse, 6),
        "mse": round(mse, 6),
        "rmse": round(mse**0.5, 6),
        "mae": round(float(err.abs().mean()), 6),
        "r2": round(1.0 - mse / var, 4) if var > 0 else 0.0,
    }


def smape(pred: Any, y: Any) -> float:
    """Symmetric mean absolute percentage error, in percent (0 to 200).

    ``sMAPE = 100 / n * sum(2 * |F - A| / (|A| + |F|))`` over every forecast ``F`` and actual ``A``. A term whose actual
    and forecast are both 0 is a perfect forecast and counts as 0 (the formula would divide by zero).
    """
    import torch

    denominator = pred.abs() + y.abs()
    terms = torch.where(denominator > 0, 2 * (pred - y).abs() / denominator.clamp(min=1e-12), torch.zeros_like(pred))
    return float(100 * terms.mean())


def naive_scale(series: Any, lag: int = 1) -> float:
    """In-sample error of the naive forecast ``y[t] = y[t - lag]``: ``mean(|y[t] - y[t - lag]|)``, MASE's scale.

    ``series`` is a 1-D array or tensor in time order; fewer than ``lag + 1`` values give 0.
    """
    values = np.asarray(series, dtype=np.float64).reshape(-1)
    if len(values) <= lag:
        return 0.0
    return float(np.abs(values[lag:] - values[:-lag]).mean())


def mase(pred: Any, y: Any, scale: float) -> float | None:
    """Mean absolute scaled error (Hyndman and Koehler 2006): ``mean(|F - A|) / scale``, with ``scale`` from
    `naive_scale`. Below 1 the model beats the naive forecast. None when the scale is 0 (a constant series)."""
    if scale <= 0:
        return None
    return float((pred - y).abs().mean()) / scale


def forecasting_metrics(out: Any, y: Any, scale: float) -> dict[str, Any]:
    """Regression metrics plus sMAPE and MASE (MASE left out when ``scale`` is 0); ``y`` is ``[N]`` or ``[N, H]``."""
    pred = _aligned(out, y)
    metrics = regression_metrics(out, y)
    metrics["smape"] = round(smape(pred, y), 4)
    scaled = mase(pred, y, scale)
    if scaled is not None:
        metrics["mase"] = round(scaled, 4)
    return metrics


def mistakes(logits: Any, y: Any, classes: list[str], ids: list[int], files: list[str] | None) -> list[dict[str, Any]]:
    """Wrong predictions, most confident first: what the Evaluation screen's 'hardest mistakes' lists."""
    probs = logits.softmax(dim=-1)
    confidence, pred = probs.max(dim=-1)
    wrong = (pred != y).nonzero().flatten().tolist()
    found = [
        {
            "sample_id": str(ids[i]),
            "file": files[i] if files else None,
            "true_class": classes[int(y[i])],
            "predicted_class": classes[int(pred[i])],
            "confidence": round(float(confidence[i]), 4),
        }
        for i in wrong
    ]
    return sorted(found, key=lambda m: -float(m["confidence"]))
