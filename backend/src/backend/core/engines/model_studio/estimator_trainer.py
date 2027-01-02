"""Fit a Model Studio estimator graph (scikit-learn) on a table: the counterpart of ``trainer.train_graph`` for graphs
whose nodes are ``estimator.*`` components (``estimators.py``). ``train_graph`` hands such graphs here.

Plain module: no FastAPI, pipeline-engine or Redis imports. Progress and pause/stop go through ``RunHooks``.

An estimator fits in one call, so control is honoured where the library allows it:

- random forests and histogram gradient boosting are fitted in about ten chunks with ``warm_start`` (more trees or
  boosting rounds per chunk), checking pause and stop after each chunk. A stop keeps the trees fitted so far;
- cross-validation checks between folds;
- every other estimator is checked before and after its single ``fit`` call. A stop that arrives during that call
  takes effect when it returns, and the finished model is kept. A stop before any model exists saves nothing
  (``model_saved: false``).

Data: the same tables as the neural-network trainer (numeric feature columns, one target column). Classifiers and
regressors need the target; k-means and PCA use every numeric column (or all but ``target_column`` when it is set).
Features are NOT standardised implicitly: add a scaler node (the validator warns when a scale-sensitive estimator has
none). The output folder holds ``model.skops`` (fitted pipeline, see ``estimator_runtime`` for the trust boundary),
``model.py`` (generated code), ``graph.json``, ``spec.json``, ``metrics.json`` and ``input_reference.json``.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.data import (
    MIN_ROWS,
    DataError,
    DataSpec,
    load_dataset,
    split_indices,
    split_seed,
)
from backend.core.engines.ml.modalities.tabular.data import read_table
from backend.core.engines.ml.runtime import estimator_runtime, input_stats, manifest
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.targets import stop_reason
from backend.core.engines.model_studio import estimators
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.validator import GRAPH_IN, analyze

logger = logging.getLogger(__name__)

WARM_START_PARAM = {
    "RandomForestClassifier": "n_estimators",
    "RandomForestRegressor": "n_estimators",
    "HistGradientBoostingClassifier": "max_iter",
    "HistGradientBoostingRegressor": "max_iter",
}
CHUNKS = 10
SILHOUETTE_SAMPLE = 5000
PAUSE_POLL_SECONDS = 0.5
MIN_CV_FOLDS = 2


class EstimatorTrainingError(DataError):
    """The estimator graph and the data do not fit together, or the data cannot be read."""


def _load(plan: estimators.Plan, p: Any, in_shape: list[int | None]) -> tuple[np.ndarray, np.ndarray | None, DataSpec]:
    path = Path(p.dataset_path)
    if plan.supervised:
        if p.task not in ("auto", plan.task):
            raise EstimatorTrainingError(
                f"E-EST-005: {plan.final.definition.label} is a {plan.task} model but the training task is '{p.task}'. "
                f"Pick a {p.task} estimator or set the task to {plan.task}."
            )
        x, y, spec = load_dataset(path, p.target_column, p.task, in_shape)
        if spec.kind != "tabular":
            raise EstimatorTrainingError(
                "E-EST-006: estimators train on tables (CSV, Parquet, JSONL), not image folders"
            )
        if len(spec.targets) > 1:
            raise EstimatorTrainingError(
                f"E-EST-005: {plan.final.definition.label} predicts one target column; the data has {len(spec.targets)}"
            )
        mismatch = estimators.check_task(plan, spec.task, spec.target)
        if mismatch:
            raise EstimatorTrainingError(mismatch)
        return x, y, spec
    if path.is_dir():
        raise EstimatorTrainingError("E-EST-006: estimators train on tables (CSV, Parquet, JSONL), not image folders")
    if not path.is_file():
        raise EstimatorTrainingError(f"Dataset not found or not supported: {path} (CSV, Parquet, JSONL)")
    frame = read_table(path)
    if len(frame) < MIN_ROWS:
        raise EstimatorTrainingError(f"{path.name} has {len(frame)} rows; at least {MIN_ROWS} are needed")
    columns = [str(c) for c in frame.columns if str(c) != p.target_column]
    numeric = [c for c in columns if np.issubdtype(frame[c].dtype, np.number)]
    if not numeric:
        raise EstimatorTrainingError(f"{path.name} has no numeric feature columns")
    x = frame[numeric].to_numpy(dtype=np.float32)
    if np.isnan(x).any():
        raise EstimatorTrainingError("The feature columns contain missing values; fill or drop them first")
    return x, None, DataSpec(kind="tabular", task=plan.task, input_name="", output_name="", features=numeric)


def _score(
    plan: estimators.Plan, model: Any, x: np.ndarray, y: np.ndarray | None, n_classes: int, seed: int
) -> dict[str, float]:
    """Metrics of a fitted pipeline on ``x`` (and ``y`` for supervised models)."""
    from sklearn import metrics as m

    steps = model.steps
    features = model[:-1].transform(x) if len(steps) > 1 else x
    final = model[-1]
    if plan.role == "classifier" and y is not None:
        proba = final.predict_proba(features)
        pred = proba.argmax(axis=1)
        out = {
            "accuracy": float(m.accuracy_score(y, pred)),
            "macro_f1": float(m.f1_score(y, pred, average="macro", zero_division=0)),
        }
        labels = list(range(n_classes))
        try:
            out["loss"] = float(m.log_loss(y, proba, labels=labels))
            if n_classes == 2:  # noqa: PLR2004
                out["auc"] = float(m.roc_auc_score(y, proba[:, 1]))
            else:
                out["auc"] = float(m.roc_auc_score(y, proba, multi_class="ovr", labels=labels))
        except ValueError:  # one class in the scored rows: no AUC
            logger.debug("AUC or log loss not defined on these rows")
        return out
    if plan.role == "regressor" and y is not None:
        pred = final.predict(features)
        mse = float(m.mean_squared_error(y, pred))
        return {
            "r2": float(m.r2_score(y, pred)),
            "rmse": math.sqrt(mse),
            "mae": float(m.mean_absolute_error(y, pred)),
            "mse": mse,
            "loss": mse,
        }
    if plan.role == "clusterer":
        labels_ = final.predict(features)
        out = {"clusters_used": float(len(set(labels_.tolist())))}
        if 2 <= len(set(labels_.tolist())) < len(labels_):  # noqa: PLR2004
            take = np.random.RandomState(seed).permutation(len(features))[:SILHOUETTE_SAMPLE]
            if len(set(labels_[take].tolist())) >= 2:  # noqa: PLR2004
                out["silhouette"] = float(m.silhouette_score(features[take], labels_[take]))
            out["davies_bouldin"] = float(m.davies_bouldin_score(features, labels_))
        inertia = getattr(final, "inertia_", None)
        if inertia is not None:
            out["inertia"] = float(inertia)
        return out
    out = {"n_features_out": float(np.asarray(final.transform(features)).shape[1])}
    ratio = getattr(final, "explained_variance_ratio_", None)
    if ratio is not None:
        out["explained_variance"] = float(np.sum(ratio))
    return out


def train_estimator(params: Any, hooks: RunHooks | None = None) -> dict[str, Any]:
    """Fit the graph's pipeline; returns paths, metrics and the cross-validation summary. ``params`` is a
    ``trainer.GraphTrainingParams`` (``cv_folds`` and the data options are used; the gradient options are ignored)."""
    hooks = hooks or RunHooks()
    started = time.time()
    package = ModelPackage.model_validate(params.package)
    analysis = analyze(package)
    if analysis.errors or analysis.definition is None:
        first = analysis.errors[0].message if analysis.errors else "it has no definition"
        raise EstimatorTrainingError(
            f"The graph has {len(analysis.errors)} error(s); open it in Model Studio and fix them first ({first})"
        )
    plan = estimators.plan_of(analysis)
    in_type = analysis.types[(GRAPH_IN, plan.inputs[0])]
    in_shape = [analysis.env.concrete(d) for d in in_type.shape]
    data_path = Path(params.dataset_path)
    hooks.report(2, f"Reading {data_path.name}", {})
    x, y, spec = _load(plan, params, in_shape)
    if len(in_shape) != 2 or in_shape[1] != x.shape[1]:  # noqa: PLR2004 ([B, F])
        raise EstimatorTrainingError(
            f"The data has {x.shape[1]} feature columns, so the graph input must be [B, {x.shape[1]}]; "
            f"it is {in_shape}. Set the input shape in Model Studio."
        )
    spec.input_name, spec.output_name = plan.inputs[0], next(iter(plan.outputs))
    val_idx, train_idx = split_indices(len(x), params.validation_split, split_seed(params.data_seed, params.seed))
    n_classes = len(spec.classes)
    if plan.role == "classifier" and y is not None:
        missing = sorted(set(range(n_classes)) - set(y[train_idx].tolist()))
        if missing:
            raise EstimatorTrainingError(
                f"Class '{spec.classes[missing[0]]}' has no training rows after the split; "
                "lower validation_split or add rows of that class"
            )
    x_train, y_train = x[train_idx], (y[train_idx] if y is not None else None)

    paused_seconds = 0.0
    progress = 5.0

    def stopped_now() -> bool:
        nonlocal paused_seconds
        signal = hooks.control()
        if signal == "paused":
            hooks.report(progress, "Training paused", {})
            t0 = time.time()
            while signal == "paused":
                time.sleep(PAUSE_POLL_SECONDS)
                signal = hooks.control()
            paused_seconds += time.time() - t0
        return signal == "stopped"

    stopped = False
    cv_summary: dict[str, Any] | None = None
    if params.cv_folds >= MIN_CV_FOLDS and plan.supervised and y_train is not None:
        cv_summary, stopped = _cross_validate(plan, params, x_train, y_train, n_classes, hooks, stopped_now)
    elif params.cv_folds >= MIN_CV_FOLDS:
        hooks.report(progress, "Cross-validation applies to classifiers and regressors; skipped", {})

    model = estimators.build_pipeline(plan)
    model_saved = False
    fit_complete = False
    if not stopped and not stopped_now():
        progress = 40.0
        hooks.report(progress, f"Fitting {plan.final.definition.label} on {len(x_train)} rows", {})
        fit_complete, stopped = _fit(model, plan, x_train, y_train, hooks, stopped_now)
        model_saved = True
        if not stopped and stopped_now():  # a stop that arrived during a single fit call: keep the finished model
            stopped = True
    else:
        stopped = True

    out_dir = Path(params.output_dir)
    metrics: dict[str, Any] = {}
    sizes = 0
    if model_saved:
        sizes = estimators.fitted_size(model)
        scored_x, scored_y, prefix = (
            (x[val_idx], y[val_idx] if y is not None else None, "val_")
            if len(val_idx)
            else (x_train, y_train, "train_")
        )
        metrics = {
            f"{prefix}{k}": round(v, 6)
            for k, v in _score(plan, model, scored_x, scored_y, n_classes, params.seed).items()
        }
        if prefix == "val_":
            train_metrics = _score(plan, model, x_train, y_train, n_classes, params.seed)
            if "loss" in train_metrics:
                metrics["train_loss"] = round(train_metrics["loss"], 6)
        _write_model(out_dir, model, package, analysis, spec, plan, sizes, x_train, data_path, params.seed)
    revision = content_hash(package)
    result = {
        "model_path": str(out_dir) if model_saved else "",
        "model_saved": model_saved,
        "model_format": estimator_runtime.FORMAT,
        "dataset_path": str(data_path.resolve()),
        "dataset_rows": len(x),
        "validation_split": params.validation_split,
        "seed": params.seed,
        "data_seed": split_seed(params.data_seed, params.seed),
        "graph_revision": revision,
        "resumed_from": "",
        "checkpoint": "",
        "task": plan.task,
        "objective": plan.final.definition.cls,
        "estimator": {
            "id": plan.final.definition.id,
            "steps": [s.definition.id for s in plan.steps],
            "fit_complete": fit_complete,
        },
        "data_kind": "tabular",
        "normalisation": None,
        "online_augment": None,
        "classes": spec.classes,
        "parameters": {"total": sizes, "unit": "fitted values (coefficients, tree nodes, stored rows)"},
        "metrics": metrics,
        "cross_validation": cv_summary,
        "best_epoch": 0,
        "epochs": 0,
        "steps": 0,
        "history": [],
        "stopped_early": stopped,
        "early_stopped": False,
        "target_met": False,
        "stop_reason": stop_reason(stopped=stopped, target_hit=False, early_stopped=False, has_target=False),
        "notes": [
            n
            for n in (
                "resume_from is ignored: estimators have no checkpoints" if params.resume_from else "",
                "target_metric and early stopping do not apply to estimators" if params.target_metric else "",
            )
            if n
        ],
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "seconds": round(time.time() - started - paused_seconds, 2),
        "device": "cpu",
    }
    if model_saved:
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    hooks.report(100, "Training finished" + (" (stopped)" if stopped else ""), metrics)
    return result


def _fit(
    model: Any, plan: estimators.Plan, x: np.ndarray, y: np.ndarray | None, hooks: RunHooks, stopped_now: Any
) -> tuple[bool, bool]:
    """Fit the pipeline; returns (finished, stopped). Forests and boosting are fitted in chunks (warm start)."""
    final = plan.final
    key = WARM_START_PARAM.get(final.definition.cls)
    total = int(final.params[key]) if key else 0
    if not key or total < CHUNKS:
        model.fit(x, y)
        return True, False
    features = model[:-1].fit_transform(x, y) if len(plan.steps) > 1 else x
    est = model[-1]
    est.set_params(warm_start=True)
    step = max(1, total // CHUNKS)
    done = 0
    while done < total:
        done = min(total, done + step)
        est.set_params(**{key: done})
        est.fit(features, y)
        hooks.report(40 + 55 * done / total, f"{key} {done}/{total}", {})
        if done < total and stopped_now():
            est.set_params(warm_start=False)
            return False, True
    est.set_params(warm_start=False)
    return True, False


def _cross_validate(
    plan: estimators.Plan, params: Any, x: np.ndarray, y: np.ndarray, n_classes: int, hooks: RunHooks, stopped_now: Any
) -> tuple[dict[str, Any], bool]:
    from sklearn.base import clone
    from sklearn.model_selection import KFold, StratifiedKFold

    folds = params.cv_folds
    note = ""
    if plan.role == "classifier":
        smallest = int(np.bincount(y, minlength=n_classes).min())
        if smallest >= folds:
            splitter: Any = StratifiedKFold(folds, shuffle=True, random_state=split_seed(params.data_seed, params.seed))
        else:
            splitter, note = (
                KFold(folds, shuffle=True, random_state=split_seed(params.data_seed, params.seed)),
                "a class has fewer rows than folds: plain k-fold",
            )
    else:
        splitter = KFold(folds, shuffle=True, random_state=split_seed(params.data_seed, params.seed))
    base = estimators.build_pipeline(plan)
    per_fold: list[dict[str, float]] = []
    for i, (tr, te) in enumerate(splitter.split(x, y), start=1):
        if stopped_now():
            return {"folds": folds, "completed": len(per_fold), "metrics": _summary(per_fold), "note": note}, True
        fold_model = clone(base)
        fold_model.fit(x[tr], y[tr])
        scores = _score(plan, fold_model, x[te], y[te], n_classes, params.seed)
        per_fold.append(scores)
        hooks.report(
            5 + 30 * i / folds,
            f"Cross-validation fold {i}/{folds}",
            {f"cv_{k}": round(v, 5) for k, v in scores.items()},
        )
    return {"folds": folds, "completed": len(per_fold), "metrics": _summary(per_fold), "note": note}, False


def _summary(per_fold: list[dict[str, float]]) -> dict[str, dict[str, Any]]:
    names = sorted({k for f in per_fold for k in f})
    return {
        k: {
            "mean": round(float(np.mean([f[k] for f in per_fold if k in f])), 6),
            "std": round(float(np.std([f[k] for f in per_fold if k in f])), 6),
            "folds": [round(f[k], 6) for f in per_fold if k in f],
        }
        for k in names
    }


def _write_model(
    out_dir: Path,
    model: Any,
    package: ModelPackage,
    analysis: Any,
    spec: DataSpec,
    plan: estimators.Plan,
    size: int,
    x_train: np.ndarray,
    data_path: Path,
    seed: int,
) -> None:
    import sklearn

    out_dir.mkdir(parents=True, exist_ok=True)
    digest = estimator_runtime.save_model(model, out_dir / estimator_runtime.MODEL_FILE)
    (out_dir / "model.py").write_text(generate(analysis)["files"]["model.py"], encoding="utf-8")
    (out_dir / "graph.json").write_text(json.dumps(package.model_dump(mode="json"), indent=2), encoding="utf-8")
    document = {
        **spec.saved(),
        "format": estimator_runtime.FORMAT,
        "model_sha256": digest,
        "sklearn_version": sklearn.__version__,
        "fitted_size": size,
        "final_estimator": plan.final.definition.id,
        "outputs": {name: list(src) for name, src in plan.outputs.items()},
    }
    (out_dir / "spec.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    manifest.record(out_dir)
    features = input_stats.tabular_features(x_train, spec.features)
    input_stats.write_reference(out_dir, input_stats.build_reference("tabular", features, x_train, seed))
