"""Table transform steps: filter rows, select columns, remove duplicate rows. They act on every row's ``fields``,
so they also work on the values of image rows (file, label, split)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt, split_names

Operator = Literal[
    "equals", "not_equals", "greater", "greater_or_equal", "less", "less_or_equal", "contains", "empty", "not_empty"
]
OPERATOR_LABELS = {
    "equals": "=",
    "not_equals": "≠",
    "greater": ">",
    "greater_or_equal": "≥",
    "less": "<",
    "less_or_equal": "≤",
    "contains": "contains",
    "empty": "is empty",
    "not_empty": "is not empty",
}


class FilterSettings(StepSettings):
    column: str = Field(default="", json_schema_extra={"label": "Column", "type": "text", "columns": "one"})
    operator: Operator = Field(
        default="equals",
        json_schema_extra={
            "label": "Keep rows where",
            "type": "select",
            "options": [opt(k, v) for k, v in OPERATOR_LABELS.items()],
        },
    )
    value: str = Field(default="", json_schema_extra={"label": "Value", "type": "text"})


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def _keep(cell: Any, operator: str, wanted: str) -> bool:
    empty = cell is None or (isinstance(cell, str) and not cell.strip())
    if operator in ("empty", "not_empty"):
        return empty == (operator == "empty")
    if operator == "contains":
        return not empty and wanted.lower() in str(cell).lower()
    left, right = _as_number(cell), _as_number(wanted)
    if operator in ("equals", "not_equals"):
        if left is not None and right is not None:
            same = left == right
        else:
            same = ("" if cell is None else str(cell)) == wanted
        return same == (operator == "equals")
    if left is None or right is None:
        return False  # an order comparison needs two numbers
    return {
        "greater": left > right,
        "greater_or_equal": left >= right,
        "less": left < right,
        "less_or_equal": left <= right,
    }[operator]


def run_filter(node_id: str, s: FilterSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if not s.column:
        raise StepError("Enter the column to filter on", node_id, "column")
    if rows and not any(s.column in row.fields for row in rows):
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    out = []
    for row in rows:
        ctx.checkpoint()
        if _keep(row.fields.get(s.column), s.operator, s.value):
            out.append(row)
    return StepResult(out)


def pandas_filter(node_id: str, s: FilterSettings, df: Any, ctx: RunContext) -> Any:
    if not s.column:
        raise StepError("Enter the column to filter on", node_id, "column")
    if len(df) and s.column not in df.columns:
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    if not len(df):
        return df
    return df[df[s.column].map(lambda cell: _keep(cell, s.operator, s.value))]


class SelectSettings(StepSettings):
    columns: str = Field(default="", json_schema_extra={"label": "Columns", "type": "text", "columns": "many"})
    mode: Literal["keep", "drop"] = Field(
        default="keep",
        json_schema_extra={"label": "Mode", "type": "select", "options": [opt("keep", "Keep"), opt("drop", "Drop")]},
    )


def run_select(node_id: str, s: SelectSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    names = split_names(s.columns)
    if not names:
        raise StepError("Enter at least one column", node_id, "columns")
    present = {key for row in rows for key in row.fields}
    unknown = [name for name in names if name not in present]
    warnings: list[tuple[str, str | None]] = []
    if rows and unknown:
        warnings.append((f"No column {', '.join(map(repr, unknown))} in the input", "columns"))
    wanted = set(names)
    out = [
        Row(
            row.id, {k: v for k, v in row.fields.items() if (k in wanted) == (s.mode == "keep")}, row.image, row.variant
        )
        for row in rows
    ]
    return StepResult(out, warnings=warnings)


def pandas_select(node_id: str, s: SelectSettings, df: Any, ctx: RunContext) -> Any:
    names = split_names(s.columns)
    if not names:
        raise StepError("Enter at least one column", node_id, "columns")
    present = [name for name in names if name in df.columns]
    return df[present] if s.mode == "keep" else df.drop(columns=present)


class DedupeSettings(StepSettings):
    columns: str = Field(
        default="",
        description="Rows with equal values in these columns are duplicates; empty = all columns",
        json_schema_extra={"label": "Columns", "type": "text", "columns": "many"},
    )


def run_dedupe(node_id: str, s: DedupeSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    names = split_names(s.columns)
    seen: set[str] = set()
    out = []
    for row in rows:
        ctx.checkpoint()
        values = {k: row.fields.get(k) for k in names} if names else row.fields
        key = json.dumps(values, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return StepResult(out)


def pandas_dedupe(node_id: str, s: DedupeSettings, df: Any, ctx: RunContext) -> Any:
    names = [name for name in split_names(s.columns) if name in df.columns] or list(df.columns)
    if not names:
        return df
    return df[~df[names].astype(str).duplicated()]


STEPS = [
    StepDef(
        id="filter_rows",
        name="Filter rows",
        category="transform",
        description="Keeps the rows whose column matches a condition (numbers are compared as numbers).",
        settings=FilterSettings,
        run=run_filter,
        run_pandas=pandas_filter,
        summary=lambda s: f"{s.column or '?'} {OPERATOR_LABELS[s.operator]} {s.value}".strip(),
    ),
    StepDef(
        id="select_columns",
        name="Select columns",
        category="transform",
        description="Keeps or drops columns.",
        settings=SelectSettings,
        run=run_select,
        run_pandas=pandas_select,
        summary=lambda s: f"{s.mode} {s.columns or '—'}",
    ),
    StepDef(
        id="dedupe_rows",
        name="Remove duplicate rows",
        category="transform",
        description="Keeps the first of rows with equal values.",
        settings=DedupeSettings,
        run=run_dedupe,
        run_pandas=pandas_dedupe,
        summary=lambda s: f"by {s.columns}" if s.columns else "all columns",
    ),
]
