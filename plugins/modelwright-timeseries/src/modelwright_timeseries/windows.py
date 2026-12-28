"""Turn a series into supervised rows: the last ``window_size`` values of every numeric column predict the target
``horizon`` steps after the window. The output is a plain table (``<column>__t-<k>`` features and a ``target`` column),
so training reads it with the tabular reader.

With ``horizon_steps`` H > 1 each row predicts H consecutive values instead: columns ``target__h1`` .. ``target__hH``,
where ``target__h1`` is ``horizon`` steps after the window and each next column one step later. The tabular reader
takes them together as a multi-column regression target (see `tabular.data.STEP_TARGET`)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.data import MIN_ROWS, DataError
from backend.core.engines.ml.modalities.tabular.data import TARGET, read_table

OUTPUT_FILE = "windows.csv"


def make_windows(
    dataset_path: str,
    output_dir: Path,
    *,
    target_column: str = "",
    time_column: str = "",
    window_size: int = 24,
    horizon: int = 1,
    horizon_steps: int = 1,
    stride: int = 1,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    import pandas as pd

    report = report or (lambda p, m: None)
    path = Path(dataset_path)
    if not path.is_file():
        raise DataError(f"Time series not found: {path} (a CSV, Parquet or JSONL file)")
    report(10, f"Reading {path.name}")
    frame = read_table(path)
    if time_column:
        if time_column not in frame.columns:
            raise DataError(
                f"Time column '{time_column}' is not in {path.name} (columns: {', '.join(map(str, frame.columns))})"
            )
        frame = frame.sort_values(time_column, kind="stable")
        frame = frame.drop(columns=[time_column])
    numeric = [str(c) for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    if not numeric:
        raise DataError(f"{path.name} has no numeric columns to build windows from")
    target = target_column or numeric[-1]
    if target not in numeric:
        raise DataError(
            f"Target column '{target}' is not a numeric column of {path.name} (numeric: {', '.join(numeric)})"
        )
    values = frame[numeric].to_numpy(dtype=np.float32)
    if np.isnan(values).any():
        raise DataError("The series contains missing values; fill or drop them first")
    n = len(values)
    reach = horizon + horizon_steps - 1  # steps after the window that the last target column needs
    needed = window_size + reach + MIN_ROWS - 1
    if n < needed:
        raise DataError(
            f"{path.name} has {n} rows; a window of {window_size} and a horizon of {horizon}"
            f"{f' over {horizon_steps} steps' if horizon_steps > 1 else ''} need at least {needed}"
        )

    report(40, "Building windows")
    starts = np.arange(0, n - window_size - reach + 1, stride)
    windows = np.lib.stride_tricks.sliding_window_view(values, window_size, axis=0)  # [n - w + 1, columns, w]
    features = windows[starts].reshape(len(starts), -1)
    names = [f"{c}__t-{window_size - 1 - k}" for c in numeric for k in range(window_size)]
    column = numeric.index(target)
    out = pd.DataFrame(features, columns=names)
    if horizon_steps == 1:
        out[TARGET] = values[starts + window_size - 1 + horizon, column]
    else:
        for step in range(1, horizon_steps + 1):
            out[f"{TARGET}__h{step}"] = values[starts + window_size - 1 + horizon + step - 1, column]
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / OUTPUT_FILE
    out.to_csv(out_path, index=False)
    report(95, f"Wrote {len(out)} windows")
    return {
        "output_path": str(out_path),
        "stats": {
            "rows": len(out),
            "features": len(names),
            "window_size": window_size,
            "horizon": horizon,
            "horizon_steps": horizon_steps,
            "stride": stride,
            "target_column": target,
            "columns": numeric,
        },
    }
