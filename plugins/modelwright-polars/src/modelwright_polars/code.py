"""The Polars framework's Code view: each table step as Polars code on a DataFrame (``CodeWriter``)."""

from __future__ import annotations

from typing import Any

from backend.core.features.data_pipelines.codegen.writer import CodeWriter, literal, names, required
from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.data_pipelines.steps.base import as_number
from backend.core.features.data_pipelines.steps.table_clean import SPLIT_COLUMN, parse_renames

PRELUDE = '''import polars as pl


def is_missing(name: str) -> pl.Expr:
    """Empty cells: no value, or only spaces."""
    return pl.col(name).is_null() | pl.col(name).cast(pl.String).str.strip_chars().eq("")


def number(name: str) -> pl.Expr:
    """A column as numbers; text that is not a number is null."""
    return pl.col(name).cast(pl.Float64, strict=False)


def training_rows(df: pl.DataFrame) -> pl.DataFrame:
    """The rows of the training split, or every row when there is no such split."""
    train = df.filter(pl.col("split").cast(pl.String) == "train") if "split" in df.columns else df.clear()
    return train if train.height else df
'''

COMPARE = {"greater": ">", "greater_or_equal": ">=", "less": "<", "less_or_equal": "<="}


def _filter(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    if s.operator in ("empty", "not_empty"):
        test = f"{'' if s.operator == 'empty' else '~'}is_missing({column})"
    elif s.operator == "contains":
        text = f"pl.col({column}).cast(pl.String).str.to_lowercase()"
        test = f"~is_missing({column}) & {text}.str.contains({s.value.lower()!r}, literal=True)"
    elif s.operator in COMPARE:
        if as_number(s.value) is None:
            return [f"{dst} = {src}.clear()  # {s.value!r} is not a number: no row passes"]
        test = f"number({column}) {COMPARE[s.operator]} {literal(s.value)}"
    elif as_number(s.value) is not None:
        equal = f"number({column}) == {literal(s.value)}"
        test = equal if s.operator == "equals" else f"(number({column}) != {literal(s.value)}).fill_null(True)"
    else:
        op = "==" if s.operator == "equals" else "!="
        test = f"pl.col({column}).cast(pl.String).fill_null('') {op} {s.value!r}"
    return [f"{dst} = {src}.filter({test})"]


def _select(s: Any, src: str, dst: str) -> list[str]:
    columns = names(required(s.columns, "columns"))
    if s.mode == "keep":
        return [f"{dst} = {src}.select({columns!r})"]
    return [f"{dst} = {src}.drop({columns!r}, strict=False)"]


def _dedupe(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    subset = f"subset={columns!r}, " if columns else ""
    return [f"{dst} = {src}.unique({subset}keep='first', maintain_order=True)"]


def _drop_missing(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    over = repr(columns) if columns else f"{src}.columns"
    return [f"{dst} = {src}.filter(~pl.any_horizontal([is_missing(name) for name in {over}]))"]


def _fill_missing(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    rows = src if s.column == SPLIT_COLUMN else f"training_rows({src})"  # no test value in a computed fill
    present = f"{rows}.filter(~is_missing({column}))"
    fill = {
        "value": literal(s.value),
        "mean": f"{present}.select(number({column}).mean()).item()",
        "median": f"{present}.select(number({column}).median()).item()",
        "most_frequent": f"{present}[{column}].mode()[0]",
    }[s.strategy]
    return [
        f"fill = {fill}",
        f"{dst} = {src}.with_columns(",
        f"    pl.when(is_missing({column})).then(pl.lit(fill)).otherwise(pl.col({column})).alias({column})",
        ")",
    ]


def _rename(s: Any, src: str, dst: str) -> list[str]:
    return [f"{dst} = {src}.rename({parse_renames('', s)!r}, strict=False)"]


def _sort(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    by = f"[number({column}).is_null(), number({column}), pl.col({column}).cast(pl.String)]"
    return [
        f"{dst} = pl.concat([",
        f"    {src}.filter(~is_missing({column})).sort({by}, descending={s.descending}, maintain_order=True),",
        f"    {src}.filter(is_missing({column})),",
        "])",
    ]


def _convert(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    value = {
        "number": f"number({column})",
        "integer": f"number({column}).cast(pl.Int64)",
        "text": f"pl.col({column}).cast(pl.String)",
    }.get(s.to)
    if value is None:
        raise StepError(f"Unknown type {s.to!r}")
    return [f"{dst} = {src}.with_columns({value})"]


POLARS_CODE = CodeWriter(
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
