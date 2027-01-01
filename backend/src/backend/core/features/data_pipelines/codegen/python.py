"""The built-in framework's Code view: each table step as plain Python on a list of rows (dicts)."""

from __future__ import annotations

from typing import Any

from backend.core.features.data_pipelines.codegen.writer import CodeWriter, literal, names, required
from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.data_pipelines.steps.base import as_number
from backend.core.features.data_pipelines.steps.table_clean import SPLIT_COLUMN, parse_renames

PRELUDE = '''import math
import statistics


def is_missing(value: object) -> bool:
    """An empty cell: no value, or only spaces."""
    return value is None or (isinstance(value, float) and math.isnan(value)) or (isinstance(value, str) and not value.strip())


def as_number(value: object) -> float | None:
    """A cell as a number, or None (booleans are not numbers)."""
    if isinstance(value, bool):
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def sort_key(value: object) -> tuple[int, float | str]:
    """Numbers before text, each in its own order."""
    number = as_number(value)
    return (0, number) if number is not None else (1, str(value))


def training_rows(rows: list[dict]) -> list[dict]:
    """The rows of the training split, or every row when there is no such split."""
    return [row for row in rows if row.get("split") == "train"] or rows
'''

COMPARE = {"greater": ">", "greater_or_equal": ">=", "less": "<", "less_or_equal": "<="}


def _filter(s: Any, src: str, dst: str) -> list[str]:
    cell = f"row.get({required(s.column)!r})"
    if s.operator in ("empty", "not_empty"):
        test = f"{'' if s.operator == 'empty' else 'not '}is_missing({cell})"
    elif s.operator == "contains":
        test = f"not is_missing({cell}) and {s.value.lower()!r} in str({cell}).lower()"
    elif s.operator in COMPARE:
        if as_number(s.value) is None:
            return [f"{dst} = []  # {s.value!r} is not a number: no row passes"]
        test = f"(number := as_number({cell})) is not None and number {COMPARE[s.operator]} {literal(s.value)}"
    else:
        op = "==" if s.operator == "equals" else "!="
        if as_number(s.value) is not None:
            test = f"as_number({cell}) {op} {literal(s.value)}"
        else:
            test = f"str('' if {cell} is None else {cell}) {op} {s.value!r}"
    return [f"{dst} = [row for row in {src} if {test}]"]


def _select(s: Any, src: str, dst: str) -> list[str]:
    columns = names(required(s.columns, "columns"))
    if s.mode == "keep":
        return [f"{dst} = [{{name: row[name] for name in {columns!r} if name in row}} for row in {src}]"]
    return [f"{dst} = [{{key: value for key, value in row.items() if key not in {columns!r}}} for row in {src}]"]


def _dedupe(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    key = (
        f"tuple(str(row.get(name)) for name in {columns!r})"
        if columns
        else "tuple(sorted((k, str(v)) for k, v in row.items()))"
    )
    return [
        "seen = set()",
        f"{dst} = []",
        f"for row in {src}:",
        f"    key = {key}",
        "    if key not in seen:",
        "        seen.add(key)",
        f"        {dst}.append(row)",
    ]


def _drop_missing(s: Any, src: str, dst: str) -> list[str]:
    columns = names(s.columns)
    cells = f"(row.get(name) for name in {columns!r})" if columns else "row.values()"
    return [f"{dst} = [row for row in {src} if not any(is_missing(cell) for cell in {cells})]"]


def _fill_missing(s: Any, src: str, dst: str) -> list[str]:
    column = repr(required(s.column))
    rows = src if s.column == SPLIT_COLUMN else f"training_rows({src})"  # no test value in a computed fill
    fill = {
        "value": literal(s.value),
        "mean": "statistics.fmean(as_number(cell) for cell in present)",
        "median": "statistics.median(as_number(cell) for cell in present)",
        "most_frequent": "statistics.mode(present)",
    }[s.strategy]
    lines = (
        []
        if s.strategy == "value"
        else [f"present = [row.get({column}) for row in {rows} if not is_missing(row.get({column}))]"]
    )
    return [
        *lines,
        f"fill = {fill}",
        f"{dst} = [{{**row, {column}: fill}} if is_missing(row.get({column})) else row for row in {src}]",
    ]


def _rename(s: Any, src: str, dst: str) -> list[str]:
    return [
        f"renames = {parse_renames('', s)!r}",
        f"{dst} = [{{renames.get(k, k): v for k, v in row.items()}} for row in {src}]",
    ]


def _sort(s: Any, src: str, dst: str) -> list[str]:
    cell = f"row.get({required(s.column)!r})"
    return [
        f"present = [row for row in {src} if not is_missing({cell})]",
        f"{dst} = sorted(present, key=lambda row: sort_key({cell}), reverse={s.descending}) + [",
        f"    row for row in {src} if is_missing({cell})",
        "]",
    ]


def _convert(s: Any, src: str, dst: str) -> list[str]:
    column = required(s.column)
    cell = f"row.get({column!r})"
    value = {
        "number": f"as_number({cell})",
        "integer": f"None if (number := as_number({cell})) is None else int(number)",
        "text": f"None if is_missing({cell}) else str({cell})",
    }.get(s.to)
    if value is None:
        raise StepError(f"Unknown type {s.to!r}")
    return [f"{dst} = [{{**row, {column!r}: {value}}} for row in {src}]"]


PYTHON = CodeWriter(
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
    variable="rows",
)
