"""Evaluation slices: classification metrics per subset of the evaluated samples (ISS-0112).

Slices come from what the samples carry: their true class, any low-cardinality metadata column (an image folder's
``manifest.csv`` columns, a table's categorical columns) and length buckets of a text or numeric field. Each slice
reports accuracy and macro F1 and their difference from the overall value; ``below_target`` marks a slice that is
more than ``TARGET_DROP`` below the overall accuracy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

MIN_SLICE_SAMPLES = 5
MAX_VALUES = 12  # a column with more distinct values is an identifier, not a slice
TARGET_DROP = 0.05
BUCKETS = ("short", "medium", "long")


def metrics_of(true: Sequence[Any], pred: Sequence[Any]) -> dict[str, float]:
    """Accuracy and macro F1 over the classes present in ``true`` or ``pred``."""
    if not true:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    correct = sum(1 for t, p in zip(true, pred, strict=True) if t == p)
    f1s = []
    for c in set(true) | set(pred):
        tp = sum(1 for t, p in zip(true, pred, strict=True) if t == c and p == c)
        fp = sum(1 for t, p in zip(true, pred, strict=True) if t != c and p == c)
        fn = sum(1 for t, p in zip(true, pred, strict=True) if t == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": round(correct / len(true), 4), "macro_f1": round(sum(f1s) / len(f1s), 4)}


def length_buckets(lengths: Sequence[float]) -> list[str]:
    """short / medium / long by the terciles of ``lengths``."""
    ordered = sorted(lengths)
    if not ordered:
        return []
    low, high = ordered[len(ordered) // 3], ordered[2 * len(ordered) // 3]
    return [BUCKETS[0] if v < low else BUCKETS[2] if v >= high > low else BUCKETS[1] for v in lengths]


def classification_slices(
    true: Sequence[Any],
    pred: Sequence[Any],
    metadata: Mapping[str, Sequence[Any]] | None = None,
    min_samples: int = MIN_SLICE_SAMPLES,
) -> list[dict[str, Any]]:
    """``EvaluationSlice`` rows: one per class and one per value of each metadata column that has at most
    ``MAX_VALUES`` values; slices under ``min_samples`` are left out (their metrics say nothing)."""
    overall = metrics_of(true, pred)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(true):
        groups[f"Class: {t}"].append(i)
    for column, values in (metadata or {}).items():
        distinct = {v for v in values if v not in (None, "")}
        if len(values) != len(true) or not 1 < len(distinct) <= MAX_VALUES:
            continue
        for i, v in enumerate(values):
            if v not in (None, ""):
                groups[f"{column}: {v}"].append(i)
    out = []
    for name, idx in groups.items():
        if len(idx) < min_samples:
            continue
        found = metrics_of([true[i] for i in idx], [pred[i] for i in idx])
        delta = {k: round(found[k] - overall[k], 4) for k in found}
        out.append(
            {
                "name": name,
                "samples": len(idx),
                "metrics": found,
                "delta_vs_overall": delta,
                "status": "below_target" if delta["accuracy"] < -TARGET_DROP else "meets_target",
            }
        )
    return sorted(out, key=lambda s: s["delta_vs_overall"]["accuracy"])
