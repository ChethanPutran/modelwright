"""Does training on generated rows help? (D25 §8.12): train on synthetic, test on real (TSTR), next to real-only and
real + synthetic models, all scored on the same held-out real rows. Small fixed models; tables up to
``MAX_UTILITY_ROWS`` rows per side."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd

from backend.core.engines.data_generation.records import GeneratorError

logger = logging.getLogger(__name__)

MAX_UTILITY_ROWS = 50_000
MIN_TEST_ROWS = 20
MIN_TRAIN_ROWS = 10
TEXT_LENGTH = 30  # strings averaging more than this many characters are text (TF-IDF), shorter ones categories
MAX_CLASSES_FOR_AUTO = 20  # auto picks classification for a numeric target with at most this many distinct values
MAX_TFIDF_FEATURES = 20_000
Task = Literal["auto", "classification", "regression"]


def _task(real: pd.Series, synthetic: pd.Series, task: Task) -> Literal["classification", "regression"]:
    if task != "auto":
        return task
    values = pd.concat([real, synthetic]).dropna()
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all() and values.nunique() > MAX_CLASSES_FOR_AUTO:
        return "regression"
    return "classification"


def _column_types(frame: pd.DataFrame, columns: list[str]) -> tuple[list[str], list[str], list[str]]:
    numeric, categorical, text = [], [], []
    for name in columns:
        values = frame[name].dropna()
        if not values.empty and pd.to_numeric(values, errors="coerce").notna().all():
            numeric.append(name)
        elif not values.empty and values.astype(str).str.len().mean() > TEXT_LENGTH:
            text.append(name)
        else:
            categorical.append(name)
    return numeric, categorical, text


def _model(numeric: list[str], categorical: list[str], text: list[str], task: str) -> Any:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    if text:
        parts: list[tuple[str, Any, Any]] = [
            (f"text_{i}", TfidfVectorizer(max_features=MAX_TFIDF_FEATURES, ngram_range=(1, 2), sublinear_tf=True), name)
            for i, name in enumerate(text)
        ]
        if numeric:
            parts.append(("numeric", make_pipeline(SimpleImputer(), StandardScaler()), numeric))
        if categorical:
            parts.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
        estimator: Any = LogisticRegression(max_iter=1000) if task == "classification" else Ridge()
        return make_pipeline(ColumnTransformer(parts), estimator)
    parts = []
    if numeric:
        parts.append(("numeric", "passthrough", numeric))
    if categorical:
        parts.append(
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
                categorical,
            )
        )
    boosting = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    return make_pipeline(ColumnTransformer(parts), boosting(random_state=0))


def _prepared(frame: pd.DataFrame, numeric: list[str], categorical: list[str], text: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for name in numeric:
        out[name] = pd.to_numeric(frame[name], errors="coerce")
    for name in categorical:
        out[name] = frame[name].astype(str).where(frame[name].notna(), "")
    for name in text:
        out[name] = frame[name].fillna("").astype(str)
    return out


def _scores(task: str, truth: pd.Series, predicted: Any) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score

    if task == "classification":
        return {
            "accuracy": round(float(accuracy_score(truth, predicted)), 4),
            "macro_f1": round(float(f1_score(truth, predicted, average="macro", zero_division=0)), 4),
        }
    return {
        "r2": round(float(r2_score(truth, predicted)), 4),
        "mae": round(float(mean_absolute_error(truth, predicted)), 6),
    }


def _sample(frame: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    return frame.sample(n=rows, random_state=seed) if len(frame) > rows else frame


def evaluate_utility(
    synthetic: pd.DataFrame,
    real: pd.DataFrame,
    target: str,
    task: Task = "auto",
    test_share: float = 0.3,
    seed: int = 0,
    skip: list[str] | None = None,
    checkpoint: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Scores on held-out real rows of models trained on synthetic, real and real + synthetic rows.
    GeneratorError (naming the field) when the target is missing or there are too few rows."""
    for frame, side in ((synthetic, "generated"), (real, "real")):
        if target not in frame.columns:
            raise GeneratorError(f"The {side} dataset has no column {target!r}", "target")
    synthetic = _sample(synthetic.dropna(subset=[target]), MAX_UTILITY_ROWS, seed)
    real = _sample(real.dropna(subset=[target]), MAX_UTILITY_ROWS, seed)
    skipped = set(skip or []) | {target}
    features = [c for c in synthetic.columns if c in set(real.columns) and c not in skipped]
    if not features:
        raise GeneratorError("The two datasets share no columns besides the target", "target")
    kind = _task(real[target], synthetic[target], task)
    if kind == "classification":
        real = real.assign(**{target: real[target].astype(str)})
        synthetic = synthetic.assign(**{target: synthetic[target].astype(str)})
    else:
        real = real.assign(**{target: pd.to_numeric(real[target], errors="coerce")}).dropna(subset=[target])
        synthetic = synthetic.assign(**{target: pd.to_numeric(synthetic[target], errors="coerce")}).dropna(
            subset=[target]
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(real))
    test_n = round(len(real) * test_share)
    test, real_train = real.iloc[order[:test_n]], real.iloc[order[test_n:]]
    if test_n < MIN_TEST_ROWS:
        raise GeneratorError(
            f"The real dataset gives {test_n} test rows at this share; at least {MIN_TEST_ROWS} are needed",
            "test_share",
        )
    if kind == "classification" and test[target].nunique() < 2:  # noqa: PLR2004 - a score needs two classes
        raise GeneratorError("The held-out real rows have one class only", "target")
    numeric, categorical, text = _column_types(pd.concat([real[features], synthetic[features]]), features)
    trainings = {
        "synthetic": synthetic,
        "real": real_train,
        "real_plus_synthetic": pd.concat([real_train, synthetic], ignore_index=True),
    }
    results: dict[str, Any] = {}
    x_test = _prepared(test, numeric, categorical, text)
    for name, train in trainings.items():
        checkpoint()
        if len(train) < MIN_TRAIN_ROWS or (kind == "classification" and train[target].nunique() < 2):  # noqa: PLR2004
            results[name] = {"train_rows": len(train), "error": "too few rows or one class only"}
            continue
        model = _model(numeric, categorical, text, kind)
        model.fit(_prepared(train, numeric, categorical, text), train[target])
        results[name] = {"train_rows": len(train), **_scores(kind, test[target], model.predict(x_test))}
    logger.info("Utility of %d generated rows on %d real test rows: %s", len(synthetic), len(test), results)
    return {
        "task": kind,
        "target": target,
        "metric": "macro_f1" if kind == "classification" else "r2",
        "test_rows": len(test),
        "features": features,
        "models": results,
    }
