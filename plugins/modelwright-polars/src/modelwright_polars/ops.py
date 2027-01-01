"""The table steps on a Polars DataFrame (document framework ``polars``, plugin ``modelwright-polars``).

Each function takes the step's settings and a frame from ``bridge`` (it has the position column ``POS``, which
it keeps) and returns a ``NativeResult``. Results match the row engine's, with these exceptions: text is a number
only when it is decimal or scientific notation (``NUMBER_PATTERN``), so ``1_000`` is text here and a number there;
and the "unknown column" cases follow the pandas engine (an unknown column in Drop missing values is ignored).
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl

from backend.core.features.data_pipelines.native_bridge import FILLED, HIDDEN, NUMBER_PATTERN, POS
from backend.core.features.data_pipelines.rows import RunContext, StepError
from backend.core.features.data_pipelines.steps.base import NativeResult, split_names
from backend.core.features.data_pipelines.steps.base import as_number as _as_number
from backend.core.features.data_pipelines.steps.table_clean import SPLIT_COLUMN, TRAIN, no_values, parse_renames

Warnings = list[tuple[str, str | None]]
Result = NativeResult


def _data_columns(df: pl.DataFrame) -> list[str]:
    return [name for name in df.columns if name not in HIDDEN]


def _need_column(node_id: str, df: pl.DataFrame, name: str, message: str = "Enter the column") -> None:
    if not name:
        raise StepError(message, node_id, "column")
    if df.height and name not in df.columns:
        raise StepError(f"No column {name!r} in the input", node_id, "column")


def _blank(df: pl.DataFrame, name: str, nan: bool) -> pl.Expr:
    """Empty cell: null, text of spaces only and, with ``nan``, a NaN."""
    column, dtype = pl.col(name), df.schema[name]
    if dtype == pl.Utf8:
        return column.is_null() | (column.str.strip_chars() == "")
    if dtype in (pl.Float32, pl.Float64) and nan:
        return column.is_null() | column.is_nan()
    return column.is_null()


def _text(df: pl.DataFrame, name: str) -> pl.Expr:
    """The cell as Python's ``str`` would show it."""
    column, dtype = pl.col(name), df.schema[name]
    if dtype == pl.Boolean:
        return pl.when(column).then(pl.lit("True")).when(~column).then(pl.lit("False")).otherwise(None)
    return column.cast(pl.Utf8)


def _number(df: pl.DataFrame, name: str) -> pl.Expr:
    """The cell as a float; null where it is not a number (and for booleans)."""
    column, dtype = pl.col(name), df.schema[name]
    if dtype == pl.Utf8:
        stripped = column.str.strip_chars()
        return pl.when(stripped.str.contains(NUMBER_PATTERN)).then(stripped.cast(pl.Float64, strict=False))
    if dtype == pl.Boolean:
        return pl.lit(None, dtype=pl.Float64)
    return column.cast(pl.Float64)


# --- filter rows ------------------------------------------------------------------------------------------------------
def _keep(df: pl.DataFrame, s: Any) -> pl.Expr:
    name, wanted = s.column, s.value
    empty = _blank(df, name, nan=False)
    text, number, right = _text(df, name), _number(df, name), _as_number(wanted)
    if s.operator in ("empty", "not_empty"):
        return empty if s.operator == "empty" else ~empty
    if s.operator == "contains":
        return (~empty & text.str.to_lowercase().str.contains(wanted.lower(), literal=True)).fill_null(False)
    if s.operator in ("equals", "not_equals"):
        same_text = text.fill_null("") == wanted
        same: pl.Expr
        if right is None:
            same = same_text
        elif math.isnan(right):
            same = pl.when(number.is_not_null()).then(pl.lit(False)).otherwise(same_text)
        else:
            same = pl.when(number.is_not_null()).then(number == right).otherwise(same_text)
        return same if s.operator == "equals" else ~same
    if right is None or math.isnan(right):
        return pl.lit(False)  # an order comparison needs two numbers
    compared = {
        "greater": number > right,
        "greater_or_equal": number >= right,
        "less": number < right,
        "less_or_equal": number <= right,
    }[s.operator]
    return (compared & ~number.is_nan()).fill_null(False)


def polars_filter(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column, "Enter the column to filter on")
    return NativeResult(df.filter(_keep(df, s)))


# --- select columns ---------------------------------------------------------------------------------------------------
def polars_select(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    names = split_names(s.columns)
    if not names:
        raise StepError("Enter at least one column", node_id, "columns")
    unknown = [name for name in names if name not in df.columns]
    warnings: Warnings = [(f"No column {', '.join(map(repr, unknown))} in the input", "columns")] if unknown else []
    wanted = set(names)
    kept = [name for name in _data_columns(df) if (name in wanted) == (s.mode == "keep")]
    return NativeResult(df.select([POS, *kept]), warnings)


# --- remove duplicate rows --------------------------------------------------------------------------------------------
def polars_dedupe(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    names = split_names(s.columns)
    subset = [name for name in names if name in df.columns] if names else _data_columns(df)
    if not subset:
        return NativeResult(df.head(1))  # every row has the same (empty) key
    return NativeResult(df.unique(subset=subset, keep="first", maintain_order=True))


# --- drop missing values ----------------------------------------------------------------------------------------------
def polars_drop_missing(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    names = [n for n in split_names(s.columns) if n in df.columns] if s.columns.strip() else _data_columns(df)
    if not names:
        return NativeResult(df)
    return NativeResult(df.filter(~pl.any_horizontal(*[_blank(df, name, nan=True) for name in names])))


# --- fill missing values ----------------------------------------------------------------------------------------------
def _fill_value(node_id: str, s: Any, df: pl.DataFrame, blank: pl.Expr) -> Any:
    if s.strategy == "value":
        number = _as_number(s.value)
        return number if number is not None else s.value
    train = df.clear()
    if SPLIT_COLUMN in df.columns and s.column != SPLIT_COLUMN:
        train = df.filter(_text(df, SPLIT_COLUMN) == TRAIN)
    present = (train if train.height else df).filter(~blank)
    if present.height == 0:
        raise no_values(node_id, s, train.height > 0)
    if s.strategy == "most_frequent":
        counts = present.group_by(s.column, maintain_order=True).agg(pl.len().alias("n"))
        return counts.sort("n", descending=True, maintain_order=True)[s.column][0]
    numbers = present.select(_number(df, s.column).alias("n"))["n"]
    if numbers.null_count():
        raise StepError(
            f"Column {s.column!r} has non-numeric values; use a fixed value or most frequent", node_id, "strategy"
        )
    return numbers.mean() if s.strategy == "mean" else numbers.median()


def polars_fill_missing(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column)
    blank = _blank(df, s.column, nan=True)
    fill = _fill_value(node_id, s, df, blank)
    marked = df.with_columns(pl.when(blank).then(None).otherwise(pl.col(s.column)).alias(s.column), blank.alias(FILLED))
    return NativeResult(marked, filled={s.column: fill})


# --- rename columns ---------------------------------------------------------------------------------------------------
def polars_rename(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    pairs = parse_renames(node_id, s)
    warnings: Warnings = [
        (f"No column {old!r} in the input", "mapping") for old in pairs if df.height and old not in df.columns
    ]
    final: dict[str, str] = {}  # new name -> source column: a later column wins a shared name, as in the row engine
    for name in _data_columns(df):
        final[pairs.get(name, name)] = name
    return NativeResult(
        df.select([POS, *[pl.col(source).alias(new) for new, source in final.items()]]), warnings, final
    )


# --- sort rows --------------------------------------------------------------------------------------------------------
def polars_sort(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column)
    if not df.height:
        return NativeResult(df)
    blank = df.select(_blank(df, s.column, nan=True).alias("b"))["b"]
    number, text = _number(df, s.column), _text(df, s.column)
    keyed = df.with_columns(
        pl.when(number.is_not_null()).then(0).otherwise(1).alias("__group"),  # numbers before text
        number.alias("__number"),
        pl.when(number.is_null()).then(text).alias("__text"),
    )
    present = keyed.filter(~blank).sort(["__group", "__number", "__text"], descending=s.descending, maintain_order=True)
    ordered = pl.concat([present, keyed.filter(blank)])  # empty values last
    return NativeResult(ordered.select(df.columns))


# --- convert column type ----------------------------------------------------------------------------------------------
def polars_cast(node_id: str, s: Any, df: pl.DataFrame, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column)
    if not df.height:
        return NativeResult(df)
    blank = _blank(df, s.column, nan=True)
    if s.to == "text":
        converted = pl.when(blank).then(None).otherwise(_text(df, s.column))
    else:
        number = _number(df, s.column)
        number = pl.when(number.is_nan()).then(None).otherwise(number)
        converted = number.cast(pl.Int64, strict=False) if s.to == "integer" else number
    out = df.with_columns(converted.alias(s.column))
    lost = int((out[s.column].is_null() & ~df.select(blank.alias("b"))["b"]).sum())
    warnings: Warnings = (
        [(f"{lost} value(s) in {s.column!r} are not numbers and were left empty", "column")] if lost else []
    )
    return NativeResult(out, warnings)


# step id -> its Polars version
OPS = {
    "filter_rows": polars_filter,
    "select_columns": polars_select,
    "dedupe_rows": polars_dedupe,
    "drop_missing": polars_drop_missing,
    "fill_missing": polars_fill_missing,
    "rename_columns": polars_rename,
    "sort_rows": polars_sort,
    "convert_type": polars_cast,
}
