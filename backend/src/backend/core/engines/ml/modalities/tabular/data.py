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
from backend.core.engines.ml.modalities.tabular import large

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


def _checked_targets(path: Path, columns: list[str], target: str) -> list[str]:
    targets = target_columns(columns, target)
    for name in targets:
        if name not in columns:
            raise DataError(f"Target column '{name}' is not in {path.name} (columns: {', '.join(columns)})")
    return targets


def _check_numeric(non_numeric: list[Any]) -> None:
    if non_numeric:
        raise DataError(f"Feature columns must be numeric; encode or drop: {', '.join(map(str, non_numeric[:8]))}")


def _one_target(y_raw: Any, task: str, target: str) -> tuple[np.ndarray, str, list[str]]:
    """The target array, the task and, for classification, the class names."""
    import pandas as pd

    if task == "auto":
        is_class = not pd.api.types.is_numeric_dtype(y_raw) or (
            pd.api.types.is_integer_dtype(y_raw) and y_raw.nunique() <= MAX_AUTO_CLASSES
        )
        task = "classification" if is_class else "regression"
    if task == "classification":
        classes = sorted(y_raw.astype(str).unique().tolist())
        index = {c: i for i, c in enumerate(classes)}
        return y_raw.astype(str).map(index).to_numpy(dtype=np.int64), task, classes
    if not pd.api.types.is_numeric_dtype(y_raw):
        raise DataError(f"Regression needs a numeric target; '{target}' is {y_raw.dtype}")
    return y_raw.to_numpy(dtype=np.float32), task, []


def _spec(task: str, targets: list[str], features: list[str], classes: list[str]) -> DataSpec:
    spec = DataSpec(
        kind="tabular",
        task=task,
        input_name="",
        output_name="",
        target=targets[0],
        features=features,
    )
    spec.classes = classes
    if len(targets) > 1:
        spec.targets = targets
    return spec


def load_tabular(path: Path, target: str, task: str) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    """``x``, ``y`` and what they are. A table too large to hold comes back as an ``x`` mapped from a file."""
    import pandas as pd

    if large.too_large(path):
        return _load_in_chunks(path, target, task)
    frame = read_table(path)
    if len(frame) < MIN_ROWS:
        raise DataError(f"{path.name} has {len(frame)} rows; at least {MIN_ROWS} are needed")
    targets = _checked_targets(path, [str(c) for c in frame.columns], target)
    if len(targets) > 1:
        return _load_multi_target(path, frame, targets, task)
    features = frame.drop(columns=targets)
    _check_numeric([c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])])
    y_raw = frame[targets[0]]
    x = features.to_numpy(dtype=np.float32)
    if np.isnan(x).any():
        raise DataError("The feature columns contain missing values; fill or drop them first")
    y, task, classes = _one_target(y_raw, task, targets[0])
    return x, y, _spec(task, targets, [str(c) for c in features.columns], classes)


def _load_in_chunks(path: Path, target: str, task: str) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    """As ``load_tabular``, in two passes over the file: one checks it and keeps the targets, one writes the features."""
    import pandas as pd

    rows, kept = 0, []
    features: list[Any] = []
    targets: list[str] = []
    non_numeric: dict[Any, None] = {}
    missing = False
    for frame in large.chunks(path):
        if not targets:
            targets = _checked_targets(path, [str(c) for c in frame.columns], target)
            features = [c for c in frame.columns if str(c) not in targets]
        rows += len(frame)
        part = frame[features]
        non_numeric.update(dict.fromkeys(c for c in features if not pd.api.types.is_numeric_dtype(part[c])))
        missing = missing or (not non_numeric and bool(np.isnan(part.to_numpy(dtype=np.float32)).any()))
        kept.append(frame[targets])
    if rows < MIN_ROWS:
        raise DataError(f"{path.name} has {rows} rows; at least {MIN_ROWS} are needed")
    _check_numeric(list(non_numeric))
    labels = pd.concat(kept, ignore_index=True)
    if len(targets) > 1:
        y, task = _many_targets(labels, targets, task), "regression"
        classes: list[str] = []
        missing = missing or bool(np.isnan(y).any())
    else:
        y, task, classes = _one_target(labels[targets[0]], task, targets[0])
    if missing:
        raise DataError("The table contains missing values; fill or drop them first")
    x = large.mapped((rows, len(features)))
    at = 0
    for frame in large.chunks(path):
        x[at : at + len(frame)] = frame[features].to_numpy(dtype=np.float32)
        at += len(frame)
    return x, y, _spec(task, targets, [str(c) for c in features], classes)


def _many_targets(labels: Any, targets: list[str], task: str) -> np.ndarray:
    """Several target columns (e.g. a forecast of the next H steps) as ``[N, len(targets)]``; regression only."""
    import pandas as pd

    if task not in ("auto", "regression"):
        raise DataError(f"Several target columns ({', '.join(targets[:4])}, ...) need regression, not {task}")
    non_numeric = [t for t in targets if not pd.api.types.is_numeric_dtype(labels[t])]
    if non_numeric:
        raise DataError(f"Regression needs numeric targets; these are not: {', '.join(non_numeric[:8])}")
    return np.asarray(labels[targets].to_numpy(dtype=np.float32))


def _load_multi_target(path: Path, frame: Any, targets: list[str], task: str) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    import pandas as pd

    y = _many_targets(frame, targets, task)
    features = frame.drop(columns=targets)
    _check_numeric([c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])])
    x = features.to_numpy(dtype=np.float32)
    if np.isnan(x).any() or np.isnan(y).any():
        raise DataError("The table contains missing values; fill or drop them first")
    return x, y, _spec("regression", targets, [str(c) for c in features.columns], [])


def load_dataset(
    path: Path, target: str, task: str, in_shape: list[int | None]
) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    return load_tabular(path, target, task)


def accepts(path: Path) -> bool:
    return path.suffix.lower() in TABULAR_SUFFIXES and path.exists()
