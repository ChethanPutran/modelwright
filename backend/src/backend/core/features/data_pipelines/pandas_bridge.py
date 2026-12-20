"""Rows <-> pandas DataFrames, so a table step can run on pandas without changing what flows between steps.

The frame has one column per field and a positional index; a step may drop or reorder rows and change values or
columns. Each result row keeps the image and variant of the row it came from (looked up by that index).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from backend.core.features.data_pipelines.rows import Row


def rows_to_frame(rows: list[Row]) -> pd.DataFrame:
    return pd.DataFrame([row.fields for row in rows], index=range(len(rows)), dtype=object)


def _clean(value: Any) -> Any:
    return None if value is None or (not isinstance(value, (str, bytes, list, dict)) and pd.isna(value)) else value


def frame_to_rows(frame: pd.DataFrame, rows: list[Row]) -> list[Row]:
    out = []
    for position, record in zip(frame.index, frame.to_dict(orient="records"), strict=True):
        source = rows[int(position)]
        fields = {str(key): _clean(value) for key, value in record.items()}
        out.append(Row(source.id, fields, source.image, source.variant))
    return out
