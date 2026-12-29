"""Rows <-> pandas DataFrames, so a table step can run on pandas without changing what flows between steps.

The frame has one column per field and a positional index; a step may drop or reorder rows and change values or
columns. Each result row keeps the image and variant of the row it came from (looked up by that index).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pandas as pd

from backend.core.features.data_pipelines.rows import Row

BATCH_ROWS = 10_000  # rows turned back between two looks at pause and stop
RENAMED = "mw_renamed"  # ``DataFrame.attrs`` key a renaming step sets: new column name -> the input column it came from


def rows_to_frame(rows: list[Row]) -> pd.DataFrame:
    return pd.DataFrame([row.fields for row in rows], index=range(len(rows)), dtype=object)


def _clean(value: Any) -> Any:
    return None if value is None or (not isinstance(value, (str, bytes, list, dict)) and pd.isna(value)) else value


def frame_to_rows(
    frame: pd.DataFrame, rows: list[Row], checkpoint: Callable[[], None] = lambda: None
) -> list[Row]:
    """Rows from the result frame. A row keeps only the fields it had: an empty cell of an input column the row did not
    have is left out (ISS-0558); a renamed column counts as the input column it came from (``RENAMED``).

    ``checkpoint`` runs between batches: on a large table this takes longer than most steps (ISS-0248)."""
    inputs = {name for row in rows for name in row.fields}
    renamed: dict[str, str] = frame.attrs.get(RENAMED, {})
    out = []
    for start in range(0, len(frame), BATCH_ROWS):
        checkpoint()
        batch = frame.iloc[start : start + BATCH_ROWS]
        for position, record in zip(batch.index, batch.to_dict(orient="records"), strict=True):
            source = rows[int(position)]
            fields = {}
            for key, value in record.items():
                name, cell = str(key), _clean(value)
                origin = renamed.get(name, name)
                if cell is None and origin in inputs and origin not in source.fields:
                    continue
                fields[name] = cell
            out.append(replace(source, fields=fields))
    return out
