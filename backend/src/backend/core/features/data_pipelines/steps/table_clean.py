"""Table cleaning steps: drop or fill missing values, rename columns, sort rows, change a column's type.

Each has a row-engine version (``run``) and a pandas version (``run_pandas``) with the same result.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import replace
from typing import Any, Literal

import pandas as pd
from pydantic import Field

from backend.core.features.data_pipelines.pandas_bridge import RENAMED
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt, split_names
from backend.core.features.data_pipelines.steps.base import as_number as _as_number

SPLIT_COLUMN = "split"  # what the Split step writes
TRAIN = "train"


def _missing(cell: Any) -> bool:
    return (
        cell is None or (isinstance(cell, str) and not cell.strip()) or (isinstance(cell, float) and math.isnan(cell))
    )


def _need_column(node_id: str, name: str, rows: list[Row], key: str = "column") -> None:
    if not name:
        raise StepError("Enter the column", node_id, key)
    if rows and not any(name in row.fields for row in rows):
        raise StepError(f"No column {name!r} in the input", node_id, key)


# --- drop rows with missing values ------------------------------------------------------------------------------------
class DropMissingSettings(StepSettings):
    columns: str = Field(
        default="",
        description="Rows with an empty value in any of these columns are dropped; empty = all columns",
        json_schema_extra={"label": "Columns", "type": "text", "columns": "many"},
    )


def run_drop_missing(node_id: str, s: DropMissingSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    names = split_names(s.columns)
    out = []
    for row in rows:
        ctx.checkpoint()
        cells = [row.fields.get(n) for n in names] if names else list(row.fields.values())
        if not any(_missing(c) for c in cells):
            out.append(row)
    return StepResult(out)


def pandas_drop_missing(node_id: str, s: DropMissingSettings, df: Any, ctx: RunContext) -> Any:
    names = [n for n in split_names(s.columns) if n in df.columns] if s.columns.strip() else list(df.columns)
    if not names:
        return df
    blank = df[names].map(_missing)
    return df[~blank.any(axis=1)]


# --- fill missing values ----------------------------------------------------------------------------------------------
class FillMissingSettings(StepSettings):
    column: str = Field(default="", json_schema_extra={"label": "Column", "type": "text", "columns": "one"})
    strategy: Literal["value", "mean", "median", "most_frequent"] = Field(
        default="value",
        json_schema_extra={
            "label": "Fill with",
            "type": "select",
            "options": [
                opt("value", "A fixed value"),
                opt("mean", "Mean"),
                opt("median", "Median"),
                opt("most_frequent", "Most frequent"),
            ],
        },
    )
    value: str = Field(default="", json_schema_extra={"label": "Value (for a fixed value)", "type": "text"})


def no_values(node_id: str, s: FillMissingSettings, training: bool) -> StepError:
    """The error of a column with nothing to compute the fill value from, the same on every framework."""
    where = " in the training rows" if training else ""
    return StepError(f"Column {s.column!r} has no values{where} to compute the {s.strategy} from", node_id, "column")


def _fill_with(node_id: str, s: FillMissingSettings, cells: list[Any], splits: list[Any]) -> Any:
    """The value for the empty cells. A computed one comes from the training rows when the rows have a split, so that no
    validation or test value reaches them (ISS-0724)."""
    if s.strategy == "value":
        number = _as_number(s.value)
        return number if number is not None else s.value
    training = s.column != SPLIT_COLUMN and TRAIN in splits
    if training:
        cells = [cell for cell, split in zip(cells, splits, strict=True) if split == TRAIN]
    present = [c for c in cells if not _missing(c)]
    if not present:
        raise no_values(node_id, s, training)
    if s.strategy == "most_frequent":
        return statistics.mode(present)
    numbers = [n for n in (_as_number(c) for c in present) if n is not None]
    if len(numbers) != len(present):
        raise StepError(
            f"Column {s.column!r} has non-numeric values; use a fixed value or most frequent", node_id, "strategy"
        )
    return statistics.fmean(numbers) if s.strategy == "mean" else statistics.median(numbers)


def warn_fill_missing(s: FillMissingSettings, rows: list[Row]) -> list[tuple[str, str | None]]:
    if s.strategy == "value" or s.column == SPLIT_COLUMN:
        return []
    if any(row.fields.get(SPLIT_COLUMN) == TRAIN for row in rows):
        return []
    if not any(_missing(row.fields.get(s.column)) for row in rows):
        return []
    return [
        (
            "The rows have no training split, so the value is computed from all of them. Put the Split step before this "
            "one, or rows kept for testing change the training rows",
            "strategy",
        )
    ]


def run_fill_missing(node_id: str, s: FillMissingSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _need_column(node_id, s.column, rows)
    fill = _fill_with(
        node_id, s, [row.fields.get(s.column) for row in rows], [row.fields.get(SPLIT_COLUMN) for row in rows]
    )
    out = []
    for row in rows:
        ctx.checkpoint()
        out.append(row.with_fields(**{s.column: fill}) if _missing(row.fields.get(s.column)) else row)
    return StepResult(out)


def pandas_fill_missing(node_id: str, s: FillMissingSettings, df: Any, ctx: RunContext) -> Any:
    if not s.column:
        raise StepError("Enter the column", node_id, "column")
    if len(df) and s.column not in df.columns:
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    if not len(df):
        return df
    fill = _fill_with(node_id, s, list(df[s.column]), list(df[SPLIT_COLUMN]) if SPLIT_COLUMN in df.columns else [])
    df = df.copy()
    # A list into an object column: Series.map would infer a dtype and turn whole numbers into floats (ISS-0555).
    cells = [fill if _missing(cell) else cell for cell in df[s.column]]
    df[s.column] = pd.Series(cells, index=df.index, dtype=object)
    return df


# --- rename columns ---------------------------------------------------------------------------------------------------
class RenameSettings(StepSettings):
    mapping: str = Field(
        default="",
        description="old:new pairs, comma-separated, e.g. 'Age:age, Sex:sex'",
        json_schema_extra={"label": "Renames", "type": "text", "columns": "renames"},
    )


def parse_renames(node_id: str, s: RenameSettings) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for part in split_names(s.mapping):
        old, sep, new = (piece.strip() for piece in part.partition(":"))
        if not sep or not old or not new:
            raise StepError(f"{part!r} is not old:new", node_id, "mapping")
        pairs[old] = new
    if not pairs:
        raise StepError("Enter at least one old:new pair", node_id, "mapping")
    return pairs


def run_rename(node_id: str, s: RenameSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    pairs = parse_renames(node_id, s)
    present = {key for row in rows for key in row.fields}
    warnings: list[tuple[str, str | None]] = [
        (f"No column {old!r} in the input", "mapping") for old in pairs if rows and old not in present
    ]
    out = [replace(r, fields={pairs.get(k, k): v for k, v in r.fields.items()}) for r in rows]
    return StepResult(out, warnings=warnings)


def pandas_rename(node_id: str, s: RenameSettings, df: Any, ctx: RunContext) -> Any:
    pairs = parse_renames(node_id, s)
    out = df.rename(columns=pairs)
    # new name -> old, so a row without the old column does not get the new one (pandas_bridge.RENAMED, ISS-0558)
    out.attrs[RENAMED] = {new: old for old, new in pairs.items() if old in df.columns}
    return out


# --- sort rows --------------------------------------------------------------------------------------------------------
class SortSettings(StepSettings):
    column: str = Field(default="", json_schema_extra={"label": "Column", "type": "text", "columns": "one"})
    descending: bool = Field(default=False, json_schema_extra={"label": "Descending", "type": "boolean"})


def _sort_key(cell: Any) -> tuple[int, Any]:
    """Missing last; numbers before text, each in their own order."""
    if _missing(cell):
        return (2, 0)
    number = _as_number(cell)
    return (0, number) if number is not None else (1, str(cell))


def run_sort(node_id: str, s: SortSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _need_column(node_id, s.column, rows)
    present = [r for r in rows if not _missing(r.fields.get(s.column))]
    absent = [r for r in rows if _missing(r.fields.get(s.column))]
    present.sort(key=lambda r: _sort_key(r.fields.get(s.column)), reverse=s.descending)
    return StepResult(present + absent)


def pandas_sort(node_id: str, s: SortSettings, df: Any, ctx: RunContext) -> Any:
    if not s.column:
        raise StepError("Enter the column", node_id, "column")
    if len(df) and s.column not in df.columns:
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    if not len(df):
        return df
    blank = df[s.column].map(_missing)
    order = sorted(df.index[~blank], key=lambda i: _sort_key(df.at[i, s.column]), reverse=s.descending)
    return df.loc[[*order, *df.index[blank]]]


# --- change a column's type -------------------------------------------------------------------------------------------
class CastSettings(StepSettings):
    column: str = Field(default="", json_schema_extra={"label": "Column", "type": "text", "columns": "one"})
    to: Literal["number", "integer", "text"] = Field(
        default="number",
        json_schema_extra={
            "label": "Convert to",
            "type": "select",
            "options": [opt("number", "Number"), opt("integer", "Whole number"), opt("text", "Text")],
        },
    )


def _cast(cell: Any, to: str) -> Any:
    if _missing(cell):
        return None
    if to == "text":
        return str(cell)
    number = _as_number(cell)
    if number is None or math.isnan(number):
        return None  # not a number: left empty, counted in the step's warning
    return int(number) if to == "integer" else number


def _cast_warning(cells: list[Any], converted: list[Any], column: str) -> list[tuple[str, str | None]]:
    lost = sum(1 for old, new in zip(cells, converted, strict=True) if new is None and not _missing(old))
    return [(f"{lost} value(s) in {column!r} are not numbers and were left empty", "column")] if lost else []


def run_cast(node_id: str, s: CastSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    _need_column(node_id, s.column, rows)
    out, cells, converted = [], [], []
    for row in rows:
        if s.column not in row.fields:  # a row without the column passes unchanged (ISS-0558)
            out.append(row)
            continue
        cells.append(row.fields[s.column])
        converted.append(_cast(cells[-1], s.to))
        out.append(row.with_fields(**{s.column: converted[-1]}))
    return StepResult(out, warnings=_cast_warning(cells, converted, s.column))


def pandas_cast(node_id: str, s: CastSettings, df: Any, ctx: RunContext) -> Any:
    if not s.column:
        raise StepError("Enter the column", node_id, "column")
    if len(df) and s.column not in df.columns:
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    if not len(df):
        return df
    df = df.copy()
    df[s.column] = pd.Series([_cast(c, s.to) for c in df[s.column]], index=df.index, dtype=object)
    return df


STEPS = [
    StepDef(
        id="drop_missing",
        name="Drop missing values",
        category="transform",
        icon="boxMinus",
        description="Removes the rows that have an empty value in the chosen columns (all columns when none are given).",
        settings=DropMissingSettings,
        run=run_drop_missing,
        run_pandas=pandas_drop_missing,
        summary=lambda s: f"in {s.columns}" if s.columns else "any column",
    ),
    StepDef(
        id="fill_missing",
        name="Fill missing values",
        category="transform",
        icon="boxPlus",
        description=(
            "Fills empty values of a column with a fixed value, the mean, the median or the most frequent value. After a "
            "Split step, these are computed from the training rows only."
        ),
        settings=FillMissingSettings,
        run=run_fill_missing,
        run_pandas=pandas_fill_missing,
        warn=warn_fill_missing,
        summary=lambda s: f"{s.column or '?'} ← {s.value if s.strategy == 'value' else s.strategy}",
    ),
    StepDef(
        id="rename_columns",
        name="Rename columns",
        category="transform",
        icon="pencil",
        description="Renames columns from old:new pairs.",
        settings=RenameSettings,
        run=run_rename,
        run_pandas=pandas_rename,
        summary=lambda s: s.mapping or "—",
    ),
    StepDef(
        id="sort_rows",
        name="Sort rows",
        category="transform",
        icon="sort",
        description="Orders the rows by a column (numbers as numbers, empty values last).",
        settings=SortSettings,
        run=run_sort,
        run_pandas=pandas_sort,
        summary=lambda s: f"{s.column or '?'} {'↓' if s.descending else '↑'}",
    ),
    StepDef(
        id="convert_type",
        name="Convert column type",
        category="transform",
        icon="exchange",
        description="Converts a column to numbers, whole numbers or text; values that are not numbers become empty. "
        "Rows without the column are left as they are.",
        settings=CastSettings,
        run=run_cast,
        run_pandas=pandas_cast,
        summary=lambda s: f"{s.column or '?'} → {s.to}",
    ),
]
