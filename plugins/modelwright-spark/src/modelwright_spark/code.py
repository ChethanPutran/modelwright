"""The Spark framework's Code view: each table step as PySpark code on a DataFrame (``CodeWriter``)."""

from __future__ import annotations

from typing import Any

from backend.core.features.data_pipelines.codegen.writer import CodeWriter, literal, names, required
from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.data_pipelines.steps.base import as_number
from backend.core.features.data_pipelines.steps.table_clean import parse_renames

PRELUDE = '''from pyspark.sql import Column, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def is_missing(name: str) -> Column:
    """Empty cells: no value, or only spaces."""
    return F.col(name).isNull() | (F.trim(F.col(name).cast("string")) == "")


def number(name: str) -> Column:
    """A column as numbers; text that is not a number is null."""
    return F.trim(F.col(name).cast("string")).try_cast("double")
'''

COMPARE = {"greater": ">", "greater_or_equal": ">=", "less": "<", "less_or_equal": "<="}


def _filter(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    if s.operator in ("empty", "not_empty"):
        test = f"{'' if s.operator == 'empty' else '~'}is_missing({column})"
    elif s.operator == "contains":
        test = f"~is_missing({column}) & F.lower(F.col({column}).cast('string')).contains({s.value.lower()!r})"
    elif s.operator in COMPARE:
        if as_number(s.value) is None:
            return [f"{dst} = {src}.limit(0)  # {s.value!r} is not a number: no row passes"]
        test = f"number({column}) {COMPARE[s.operator]} {literal(s.value)}"
    elif as_number(s.value) is not None:
        equal = f"number({column}) == {literal(s.value)}"
        test = equal if s.operator == "equals" else f"F.coalesce(number({column}) != {literal(s.value)}, F.lit(True))"
    else:
        op = "==" if s.operator == "equals" else "!="
        test = f"F.coalesce(F.col({column}).cast('string'), F.lit('')) {op} {s.value!r}"
    return [f"{dst} = {src}.filter({test})"]


def _select(s: Any, src: str, dst: str) -> list[str]:
    columns = ", ".join(map(repr, names(required(s.columns, "columns"))))
    return [f"{dst} = {src}.{'select' if s.mode == 'keep' else 'drop'}({columns})"]


def _dedupe(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    return [f"{dst} = {src}.dropDuplicates({repr(columns) if columns else ''})"]


def _drop_missing(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    over = repr(columns) if columns else f"{src}.columns"
    return [f"{dst} = {src}", f"for name in {over}:", f"    {dst} = {dst}.filter(~is_missing(name))"]


def _fill_missing(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    present = f"{src}.filter(~is_missing({column}))"
    fill = {
        "value": literal(s.value),
        "mean": f"{present}.select(F.avg(number({column}))).first()[0]",
        "median": f"{present}.select(F.median(number({column}))).first()[0]",
        "most_frequent": f"{present}.groupBy({column}).count().orderBy(F.desc('count')).first()[0]",
    }[s.strategy]
    return [
        f"fill = {fill}",
        f"fill = F.lit(fill).cast({src}.schema[{column}].dataType)  # the column keeps its type",
        f"{dst} = {src}.withColumn({column}, F.when(is_missing({column}), fill).otherwise(F.col({column})))",
    ]


def _rename(s: Any, src: str, dst: str) -> list[str]:
    return [f"{dst} = {src}.withColumnsRenamed({parse_renames('', s)!r})"]


def _sort(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    way = "desc" if s.descending else "asc"
    return [
        f"{dst} = {src}.orderBy(",
        f"    is_missing({column}),  # empty cells last",
        f"    number({column}).isNull().{way}(),  # numbers before text",
        f"    number({column}).{way}(),",
        f"    F.col({column}).cast('string').{way}(),",
        ")",
    ]


def _convert(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    value = {
        "number": f"number({column})",
        "integer": f"number({column}).try_cast('long')",
        "text": f"F.col({column}).cast('string')",
    }.get(s.to)
    if value is None:
        raise StepError(f"Unknown type {s.to!r}")
    return [f"{dst} = {src}.withColumn({column}, {value})"]


SPARK_CODE = CodeWriter(
    prelude=PRELUDE,
    steps={
        "filter_rows": _filter,
        "select_columns": _select,
        "dedupe_rows": _dedupe,
        "drop_missing": _drop_missing,
        "fill_missing": _fill_missing,
        "rename_columns": _rename,
        "sort_rows": _sort,
        "convert_type": _convert,
    },
)
