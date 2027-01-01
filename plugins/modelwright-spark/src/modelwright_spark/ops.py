"""The table steps on a Spark DataFrame (document framework ``spark``, plugin ``modelwright-spark``).

Each function takes the step's settings and a frame from ``spark_bridge`` (it has the position column ``POS``, which
it keeps) and returns a ``NativeResult``. PySpark is imported inside the functions, so the plugin loads (and reports
what is missing) without it. Results match the row engine's, with the exceptions listed in
``modelwright_polars.ops`` (the Polars plugin).
"""

from __future__ import annotations

import math
from functools import reduce
from operator import or_
from typing import Any

from backend.core.features.data_pipelines.native_bridge import FILLED, HIDDEN, NUMBER_PATTERN, ORD, POS
from backend.core.features.data_pipelines.rows import RunContext, StepError
from backend.core.features.data_pipelines.steps.base import NativeResult, split_names
from backend.core.features.data_pipelines.steps.base import as_number as _as_number
from backend.core.features.data_pipelines.steps.table_clean import SPLIT_COLUMN, TRAIN, no_values, parse_renames

Warnings = list[tuple[str, str | None]]


class _Functions:
    """``pyspark.sql.functions``, imported when first used."""

    def __getattr__(self, name: str) -> Any:
        from pyspark.sql import functions

        return getattr(functions, name)


F = _Functions()


def _col(name: str) -> Any:
    return F.col("`" + name.replace("`", "``") + "`")


def _data_columns(df: Any) -> list[str]:
    return [name for name in df.columns if name not in HIDDEN]


def _hidden(df: Any) -> list[Any]:
    """The bookkeeping columns (``POS`` and, in a fused run, ``SRC``) a step that selects columns keeps."""
    return [_col(name) for name in df.columns if name in HIDDEN]


def _need_column(node_id: str, df: Any, name: str, message: str = "Enter the column") -> None:
    if not name:
        raise StepError(message, node_id, "column")
    if name not in df.columns:
        raise StepError(f"No column {name!r} in the input", node_id, "column")


def _type(df: Any, name: str) -> str:
    return str(df.schema[name].dataType.simpleString())


def _blank(df: Any, name: str, nan: bool) -> Any:
    """Empty cell: null, text of spaces only and, with ``nan``, a NaN."""
    column, kind = _col(name), _type(df, name)
    if kind == "string":
        return column.isNull() | column.rlike(r"^\s*$")
    if kind == "double" and nan:
        return column.isNull() | F.isnan(column)
    return column.isNull()


def _text(df: Any, name: str) -> Any:
    """The cell as Python's ``str`` would show it."""
    column = _col(name)
    if _type(df, name) == "boolean":
        return F.when(column, F.lit("True")).when(~column, F.lit("False"))
    return column.cast("string")


def _number(df: Any, name: str) -> Any:
    """The cell as a double; null where it is not a number (and for booleans)."""
    column, kind = _col(name), _type(df, name)
    if kind == "string":
        stripped = F.regexp_replace(column, r"^\s+|\s+$", "")
        return F.when(stripped.rlike(NUMBER_PATTERN), stripped.try_cast("double"))
    if kind == "boolean":
        return F.lit(None).cast("double")
    return column.cast("double")


# --- filter rows ------------------------------------------------------------------------------------------------------
def _keep(df: Any, s: Any) -> Any:
    name, wanted = s.column, s.value
    empty = _blank(df, name, nan=False)
    text, number, right = _text(df, name), _number(df, name), _as_number(wanted)
    if s.operator in ("empty", "not_empty"):
        return empty if s.operator == "empty" else ~empty
    if s.operator == "contains":
        return F.coalesce(~empty & F.lower(text).contains(wanted.lower()), F.lit(False))
    if s.operator in ("equals", "not_equals"):
        same_text = F.coalesce(text, F.lit("")) == F.lit(wanted)
        if right is None:
            same = same_text
        elif math.isnan(right):
            same = F.when(number.isNotNull(), F.lit(False)).otherwise(same_text)
        else:
            same = F.when(number.isNotNull(), number == F.lit(right)).otherwise(same_text)
        return same if s.operator == "equals" else ~same
    if right is None or math.isnan(right):
        return F.lit(False)  # an order comparison needs two numbers
    compared = {
        "greater": number > F.lit(right),
        "greater_or_equal": number >= F.lit(right),
        "less": number < F.lit(right),
        "less_or_equal": number <= F.lit(right),
    }[s.operator]
    return F.coalesce(compared & ~F.isnan(number), F.lit(False))


def spark_filter(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column, "Enter the column to filter on")
    return NativeResult(df.filter(_keep(df, s)))


# --- select columns ---------------------------------------------------------------------------------------------------
def spark_select(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    names = split_names(s.columns)
    if not names:
        raise StepError("Enter at least one column", node_id, "columns")
    unknown = [name for name in names if name not in df.columns]
    warnings: Warnings = [(f"No column {', '.join(map(repr, unknown))} in the input", "columns")] if unknown else []
    wanted = set(names)
    kept = [name for name in _data_columns(df) if (name in wanted) == (s.mode == "keep")]
    return NativeResult(df.select(*_hidden(df), *[_col(name) for name in kept]), warnings)


# --- remove duplicate rows --------------------------------------------------------------------------------------------
def spark_dedupe(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    from pyspark.sql import Window

    names = split_names(s.columns)
    subset = [name for name in names if name in df.columns] if names else _data_columns(df)
    if not subset:
        return NativeResult(df.orderBy(POS).limit(1))  # every row has the same (empty) key
    first = Window.partitionBy(*[_col(name) for name in subset]).orderBy(_col(POS))
    ranked = df.withColumn("__mw_rank", F.row_number().over(first))
    return NativeResult(ranked.filter(F.col("__mw_rank") == 1).drop("__mw_rank"))


# --- drop missing values ----------------------------------------------------------------------------------------------
def spark_drop_missing(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    names = [n for n in split_names(s.columns) if n in df.columns] if s.columns.strip() else _data_columns(df)
    if not names:
        return NativeResult(df)
    return NativeResult(df.filter(~reduce(or_, [_blank(df, name, nan=True) for name in names])))


# --- fill missing values ----------------------------------------------------------------------------------------------
def _fill_value(node_id: str, s: Any, df: Any, blank: Any) -> Any:
    if s.strategy == "value":
        number = _as_number(s.value)
        return number if number is not None else s.value
    training = False
    if SPLIT_COLUMN in df.columns and s.column != SPLIT_COLUMN:
        train = df.filter(_text(df, SPLIT_COLUMN) == TRAIN)
        training = not train.isEmpty()
    present = (train if training else df).filter(~blank)
    if s.strategy == "most_frequent":
        counts = present.groupBy(_col(s.column).alias("v")).agg(F.count(F.lit(1)).alias("n"), F.min(POS).alias("f"))
        top = counts.orderBy(F.desc("n"), "f").limit(1).collect()
        if not top:
            raise no_values(node_id, s, training)
        return top[0]["v"]
    number = _number(df, s.column)
    stats = present.agg(
        F.count(F.lit(1)).alias("n"),
        F.count(number).alias("k"),
        F.avg(number).alias("mean"),
        F.median(number).alias("med"),
    ).collect()[0]
    if stats["n"] == 0:
        raise no_values(node_id, s, training)
    if stats["k"] != stats["n"]:
        raise StepError(
            f"Column {s.column!r} has non-numeric values; use a fixed value or most frequent", node_id, "strategy"
        )
    return stats["mean"] if s.strategy == "mean" else stats["med"]


def spark_fill_missing(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column)
    blank = _blank(df, s.column, nan=True)
    fill = _fill_value(node_id, s, df, blank)
    marked = df.withColumn(s.column, F.when(~blank, _col(s.column))).withColumn(FILLED, blank)
    return NativeResult(marked, filled={s.column: fill})


# --- rename columns ---------------------------------------------------------------------------------------------------
def spark_rename(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    pairs = parse_renames(node_id, s)
    warnings: Warnings = [(f"No column {old!r} in the input", "mapping") for old in pairs if old not in df.columns]
    final: dict[str, str] = {}  # new name -> source column: a later column wins a shared name, as in the row engine
    for name in _data_columns(df):
        final[pairs.get(name, name)] = name
    selected = df.select(*_hidden(df), *[_col(source).alias(new) for new, source in final.items()])
    return NativeResult(selected, warnings, final)


# --- sort rows --------------------------------------------------------------------------------------------------------
def spark_sort(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    from pyspark.sql import Window

    _need_column(node_id, df, s.column)
    number, text = _number(df, s.column), _text(df, s.column)
    group = F.when(number.isNotNull(), F.lit(0)).otherwise(F.lit(1))  # numbers before text
    text_key = F.when(number.isNull(), text)
    order = [
        F.when(_blank(df, s.column, nan=True), F.lit(1)).otherwise(F.lit(0)).asc(),  # empty values last
        group.desc() if s.descending else group.asc(),
        number.desc() if s.descending else number.asc(),
        text_key.desc() if s.descending else text_key.asc(),
        _col(POS).asc(),  # equal values keep their order
    ]
    return NativeResult(df.withColumn(ORD, F.row_number().over(Window.orderBy(*order))))


# --- convert column type ----------------------------------------------------------------------------------------------
def spark_cast(node_id: str, s: Any, df: Any, ctx: RunContext) -> NativeResult:
    _need_column(node_id, df, s.column)
    blank = _blank(df, s.column, nan=True)
    if s.to == "text":
        converted = F.when(~blank, _text(df, s.column))
    else:
        number = _number(df, s.column)
        number = F.when(~F.isnan(number), number)
        converted = number.try_cast("long") if s.to == "integer" else number
    lost = df.select(F.sum(F.when(converted.isNull() & ~blank, 1).otherwise(0)).alias("n")).collect()[0]["n"] or 0
    warnings: Warnings = (
        [(f"{lost} value(s) in {s.column!r} are not numbers and were left empty", "column")] if lost else []
    )
    return NativeResult(df.withColumn(s.column, converted), warnings)


# step id -> its Spark version
OPS = {
    "filter_rows": spark_filter,
    "select_columns": spark_select,
    "dedupe_rows": spark_dedupe,
    "drop_missing": spark_drop_missing,
    "fill_missing": spark_fill_missing,
    "rename_columns": spark_rename,
    "sort_rows": spark_sort,
    "convert_type": spark_cast,
}
