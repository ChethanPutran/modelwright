"""Read a table into feature and target arrays.

The target is one column (``target`` or the last column), or several for multi-output regression: comma-separated
names, or, when no target is given, every ``target__h<k>`` column (`STEP_TARGET`, the multi-step targets the
time-series featurizer writes). Several columns give ``y`` of shape ``[N, columns]`` and are always regression.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.data import MIN_ROWS, DataError, DataSpec

TABULAR_SUFFIXES = {".csv", ".parquet", ".jsonl", ".json"}
MAX_AUTO_CLASSES = 20  # an integer target with at most this many values is treated as classes
TARGET = "target"  # the target column of a window table (the modelwright-timeseries plugin writes them)
STEP_TARGET = re.compile(r"^target__h\d+$")  # one step of a multi-step target, e.g. target__h3
LAG_FEATURE = re.compile(r"^.+__t-\d+$")  # a window feature: <column>__t-<k>, k steps before the window's end


def is_window_table(features: Sequence[str]) -> bool:
    """Whether a table's feature columns are all window lags, i.e. it was made to train a forecaster."""
    return bool(features) and all(LAG_FEATURE.match(str(name)) for name in features)


def target_columns(columns: list[str], target: str) -> list[str]:
    """The target column(s) for a ``target`` setting: comma-separated names, or the step columns, or the last one."""
    if target in columns:
        return [target]
    if target:
        return [name.strip() for name in target.split(",") if name.strip()]
    steps = [name for name in columns if STEP_TARGET.match(name)]
    return steps or [columns[-1]]


def read_table(path: Path) -> Any:
    """Parquet, JSON / JSONL, TSV by suffix (any case); anything else is read as CSV."""
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")


def load_tabular(path: Path, target: str, task: str) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    import pandas as pd

    frame = read_table(path)
    if len(frame) < MIN_ROWS:
        raise DataError(f"{path.name} has {len(frame)} rows; at least {MIN_ROWS} are needed")
    targets = target_columns([str(c) for c in frame.columns], target)
    for name in targets:
        if name not in frame.columns:
            raise DataError(f"Target column '{name}' is not in {path.name} (columns: {', '.join(frame.columns)})")
    if len(targets) > 1:
        return _load_multi_target(path, frame, targets, task)
    target = targets[0]
    features = frame.drop(columns=[target])
    non_numeric = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    if non_numeric:
        raise DataError(f"Feature columns must be numeric; encode or drop: {', '.join(map(str, non_numeric[:8]))}")
    y_raw = frame[target]
    if task == "auto":
        is_class = not pd.api.types.is_numeric_dtype(y_raw) or (
            pd.api.types.is_integer_dtype(y_raw) and y_raw.nunique() <= MAX_AUTO_CLASSES
        )
        task = "classification" if is_class else "regression"
    spec = DataSpec(
        kind="tabular",
        task=task,
        input_name="",
        output_name="",
        target=target,
        features=[str(c) for c in features.columns],
    )
    x = features.to_numpy(dtype=np.float32)
    if np.isnan(x).any():
        raise DataError("The feature columns contain missing values; fill or drop them first")
    if task == "classification":
        classes = sorted(y_raw.astype(str).unique().tolist())
        index = {c: i for i, c in enumerate(classes)}
        y = y_raw.astype(str).map(index).to_numpy(dtype=np.int64)
        spec.classes = classes
    else:
        if not pd.api.types.is_numeric_dtype(y_raw):
            raise DataError(f"Regression needs a numeric target; '{target}' is {y_raw.dtype}")
        y = y_raw.to_numpy(dtype=np.float32)
    return x, y, spec


def _load_multi_target(path: Path, frame: Any, targets: list[str], task: str) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    """Regression on several target columns (e.g. a forecast of the next H steps): ``y`` is ``[N, len(targets)]``."""
    import pandas as pd

    if task not in ("auto", "regression"):
        raise DataError(f"Several target columns ({', '.join(targets[:4])}, ...) need regression, not {task}")
    non_numeric = [t for t in targets if not pd.api.types.is_numeric_dtype(frame[t])]
    if non_numeric:
        raise DataError(f"Regression needs numeric targets; these are not: {', '.join(non_numeric[:8])}")
    features = frame.drop(columns=targets)
    non_numeric = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    if non_numeric:
        raise DataError(f"Feature columns must be numeric; encode or drop: {', '.join(map(str, non_numeric[:8]))}")
    x = features.to_numpy(dtype=np.float32)
    y = frame[targets].to_numpy(dtype=np.float32)
    if np.isnan(x).any() or np.isnan(y).any():
        raise DataError("The table contains missing values; fill or drop them first")
    spec = DataSpec(
        kind="tabular",
        task="regression",
        input_name="",
        output_name="",
        target=targets[0],
        targets=targets,
        features=[str(c) for c in features.columns],
    )
    return x, y, spec


def load_dataset(
    path: Path, target: str, task: str, in_shape: list[int | None]
) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    return load_tabular(path, target, task)


def accepts(path: Path) -> bool:
    return path.suffix.lower() in TABULAR_SUFFIXES and path.exists()
