"""The pandas framework's Code view: each table step as pandas code on a DataFrame."""

from __future__ import annotations

from typing import Any

from backend.core.features.data_pipelines.codegen.writer import CodeWriter, literal, names, required
from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.data_pipelines.steps.base import as_number
from backend.core.features.data_pipelines.steps.table_clean import SPLIT_COLUMN, parse_renames

PRELUDE = '''import pandas as pd


def is_missing(column: pd.Series) -> pd.Series:
    """Empty cells: no value, or only spaces."""
    return column.isna() | column.astype(str).str.strip().eq("")


def sort_key(value: object) -> tuple[int, float | str]:
    """Numbers before text, each in its own order."""
    number = pd.to_numeric(value, errors="coerce")
    return (0, float(number)) if pd.notna(number) else (1, str(value))


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The rows of the training split, or every row when there is no such split."""
    train = df[df["split"].eq("train")] if "split" in df else df.iloc[:0]
    return train if len(train) else df
'''

COMPARE = {"greater": ">", "greater_or_equal": ">=", "less": "<", "less_or_equal": "<="}


def _filter(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    cell = f"{src}[{column}]"
    if s.operator in ("empty", "not_empty"):
        return [f"{dst} = {src}[{'' if s.operator == 'empty' else '~'}is_missing({cell})]"]
    if s.operator == "contains":
        return [
            f"{dst} = {src}[~is_missing({cell}) & {cell}.astype(str).str.contains({s.value!r}, case=False, regex=False)]"
        ]
    number = as_number(s.value) is not None
    if s.operator in COMPARE:
        if not number:
            return [f"{dst} = {src}.iloc[:0]  # {s.value!r} is not a number: no row passes"]
        return [f"{dst} = {src}[pd.to_numeric({cell}, errors='coerce') {COMPARE[s.operator]} {literal(s.value)}]"]
    op = "==" if s.operator == "equals" else "!="
    if number:
        return [f"{dst} = {src}[pd.to_numeric({cell}, errors='coerce') {op} {literal(s.value)}]"]
    return [f"{dst} = {src}[{cell}.fillna('').astype(str) {op} {s.value!r}]"]


def _select(s: Any, src: str, dst: str) -> list[str]:
    columns = names(required(s.columns, "columns"))
    if s.mode == "keep":
        return [f"{dst} = {src}[{columns!r}]"]
    return [f"{dst} = {src}.drop(columns={columns!r}, errors='ignore')"]


def _dedupe(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    return [f"{dst} = {src}.drop_duplicates({f'subset={columns!r}' if columns else ''})"]


def _drop_missing(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    frame = f"{src}[{columns!r}]" if columns else src
    return [f"{dst} = {src}[~{frame}.apply(is_missing).any(axis=1)]"]


def _fill_missing(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    rows = src if s.column == SPLIT_COLUMN else f"training_rows({src})"  # no test value in a computed fill
    fill = {
        "value": literal(s.value),
        "mean": "pd.to_numeric(present).mean()",
        "median": "pd.to_numeric(present).median()",
        "most_frequent": "present.mode().iloc[0]",
    }[s.strategy]
    computed = [f"present = {rows}[{column}]", "present = present[~is_missing(present)]"]
    return [
        *(computed if s.strategy != "value" else []),
        f"{dst} = {src}.copy()",
        f"{dst}.loc[is_missing({dst}[{column}]), {column}] = {fill}",
    ]


def _rename(s: Any, src: str, dst: str) -> list[str]:
    return [f"{dst} = {src}.rename(columns={parse_renames('', s)!r})"]


def _sort(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    order = f"key=lambda column: column.map(sort_key), ascending={not s.descending}, kind='stable'"
    return [
        f"blank = is_missing({src}[{column}])",
        f"{dst} = pd.concat([{src}[~blank].sort_values({column}, {order}), {src}[blank]])",
    ]


def _convert(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    numbers = f"pd.to_numeric({dst}[{column}], errors='coerce')"
    value = {
        "number": numbers,
        "integer": f"{numbers}.map(int, na_action='ignore').astype('Int64')",
        "text": f"{dst}[{column}].astype('string')",
    }.get(s.to)
    if value is None:
        raise StepError(f"Unknown type {s.to!r}")
    return [f"{dst} = {src}.copy()", f"{dst}[{column}] = {value}"]


PANDAS = CodeWriter(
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
