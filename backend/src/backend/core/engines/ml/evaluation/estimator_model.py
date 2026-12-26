"""Evaluate a model trained from a Model Studio estimator graph (scikit-learn) on a table.

Same rules as ``graph_model.evaluate_graph_model``: when the dataset is the one the model was trained on, only the
held-out validation rows are scored. Classifiers and regressors report the metrics of ``ml/tasks/metrics`` (plus the
mistakes list for classifiers); k-means reports the silhouette and Davies-Bouldin scores of the rows' clusters, and a
PCA or scaler model reports its output width (and the explained variance).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.evaluation.diagnostics import (
    LEAKAGE_REFUSED,
    MayRead,
    refused,
    table_diagnostics,
    training_table,
)
from backend.core.engines.ml.modalities.data import DataError, recorded_split_seed, split_indices
from backend.core.engines.ml.modalities.tabular.data import TABULAR_SUFFIXES, read_table
from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime
from backend.core.engines.ml.tasks.metrics import classification_metrics, mistakes, regression_metrics

SAMPLES = 5
SILHOUETTE_SAMPLE = 5000


def evaluate_estimator_model(
    model_path: str,
    dataset_path: str,
    report: Callable[[float, str], None] | None = None,
    may_read: MayRead | None = None,
) -> dict[str, Any]:
    import torch

    report = report or (lambda p, m: None)
    report(5, f"Loading estimator model {model_path}")
    em = estimator_runtime.load(model_path)
    path = Path(dataset_path)
    if not path.is_file() or path.suffix.lower() not in TABULAR_SUFFIXES:
        raise DataError(f"Dataset not found or not a table: {path} (CSV, Parquet or JSONL)")
    report(15, f"Reading {path.name}")
    frame = read_table(path)
    features = list(em.spec.get("features") or [])
    supervised = em.task in ("classification", "regression")
    target = str(em.spec.get("target") or "")
    missing = [c for c in [*features, *([target] if supervised else [])] if c not in frame.columns]
    if missing:
        raise DataError(f"{path.name} lacks column(s) the model was trained with: {', '.join(map(str, missing[:8]))}")
    x = em.tabular_array(frame[features].to_numpy(dtype=np.float32).tolist())
    labels: list[Any] = frame[target].tolist() if supervised else []
    trained = graph_runtime.training_metrics(model_path)
    split = "all"
    ids = list(range(len(x)))
    held_out: list[int] | None = None
    if trained.get("dataset_path") == str(path.resolve()) and trained.get("dataset_rows") == len(x):
        val_idx, _ = split_indices(len(x), float(trained.get("validation_split", 0)), recorded_split_seed(trained))
        if len(val_idx):
            x, split, ids = x[val_idx], "validation", [int(i) for i in val_idx]
            held_out = ids
            labels = [labels[i] for i in ids] if supervised else []
    report(30, f"Scoring {len(x)} rows ({split})")
    started = time.perf_counter()
    out = em.forward(x)
    seconds = time.perf_counter() - started
    details: dict[str, Any] = {}
    samples: list[dict[str, Any]] = []
    shown = em.predictions(out[:SAMPLES])
    if em.task == "classification":
        index = {c: i for i, c in enumerate(em.classes)}
        unknown = sorted({str(v) for v in labels} - index.keys())
        if unknown:
            raise DataError(
                f"Labels the model was not trained on: {', '.join(unknown[:8])} (it knows {', '.join(em.classes[:8])})"
            )
        y = torch.from_numpy(np.asarray([index[str(v)] for v in labels], dtype=np.int64))
        metrics, details = classification_metrics(torch.from_numpy(out.astype(np.float32)), y, em.classes)
        details["mistakes"] = mistakes(torch.from_numpy(out.astype(np.float32)), y, em.classes, ids, None)
        predicted = [em.classes[int(i)] for i in out.argmax(axis=-1)]
        train = training_table(frame, path, trained, held_out, may_read)
        details.update(table_diagnostics(frame, ids, [str(v) for v in labels], predicted, train, features, [target]))
        if refused(trained, path, may_read):
            details["leakage_check"] = LEAKAGE_REFUSED
        samples = [{"target": labels[i], **shown[i]} for i in range(len(shown))]
    elif em.task == "regression":
        try:
            y = torch.from_numpy(np.asarray(labels, dtype=np.float32))
        except (TypeError, ValueError) as exc:
            raise DataError(f"Regression needs a numeric target: {exc}") from exc
        metrics = regression_metrics(torch.from_numpy(out.astype(np.float32)), y)
        samples = [{"target": float(y[i]), **shown[i]} for i in range(len(shown))]
    else:
        metrics = _unsupervised(em, x, out)
        samples = shown
    metrics.update({"evaluated_samples": len(x), "samples_per_second": round(len(x) / max(seconds, 1e-6), 1)})
    report(90, "Collecting sample predictions")
    return {
        "metrics": metrics,
        **details,
        "samples": samples,
        "task": em.task,
        "learning_task": em.task,
        "classes": em.classes,
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": split,
        "model_format": estimator_runtime.FORMAT,
        "optimization": em.info.get("format"),
    }


def _unsupervised(em: estimator_runtime.EstimatorModel, x: np.ndarray, out: np.ndarray) -> dict[str, Any]:
    from sklearn import metrics as m

    final = em.model[-1]
    features = em.model[:-1].transform(x) if len(em.model.steps) > 1 else x
    if em.task == "clustering":
        found = len(set(out.tolist()))
        result: dict[str, Any] = {"clusters_used": found}
        if 2 <= found < len(out):  # noqa: PLR2004
            take = np.random.RandomState(0).permutation(len(features))[:SILHOUETTE_SAMPLE]
            if len(set(out[take].tolist())) >= 2:  # noqa: PLR2004
                result["silhouette"] = round(float(m.silhouette_score(features[take], out[take])), 6)
            result["davies_bouldin"] = round(float(m.davies_bouldin_score(features, out)), 6)
        return result
    result = {"n_features_out": int(out.shape[1])}
    ratio = getattr(final, "explained_variance_ratio_", None)
    if ratio is not None:
        result["explained_variance"] = round(float(np.sum(ratio)), 6)
    return result
