"""Rows <-> Polars DataFrames (plugin ``modelwright-polars``), so a table step can run on Polars without changing what
flows between steps.

The frame has the position column ``POS`` and one typed column per field (see ``native_bridge``). A step may drop,
reorder and change rows and columns but keeps ``POS``.
"""

from __future__ import annotations

import polars as pl

from backend.core.features.data_pipelines.native_bridge import (
    POS,
    ColumnPlan,
    column_order,
    column_values,
    plan_column,
    result_rows,
)
from backend.core.features.data_pipelines.rows import Row
from backend.core.features.data_pipelines.steps.base import NativeResult

_DTYPES = {"str": pl.Utf8, "int": pl.Int64, "float": pl.Float64, "bool": pl.Boolean}


def rows_to_frame(rows: list[Row]) -> tuple[pl.DataFrame, dict[str, ColumnPlan]]:
    plans: dict[str, ColumnPlan] = {}
    columns: dict[str, pl.Series] = {POS: pl.Series(POS, range(len(rows)), dtype=pl.Int64)}
    for name in column_order(rows):
        plans[name] = plan = plan_column([row.fields.get(name) for row in rows])
        columns[name] = pl.Series(name, column_values(rows, name, plan), dtype=_DTYPES[plan.kind])
    return pl.DataFrame(columns), plans


def frame_to_rows(frame: pl.DataFrame, rows: list[Row], plans: dict[str, ColumnPlan], done: NativeResult) -> list[Row]:
    return result_rows(frame.iter_rows(named=True), rows, plans, done)
