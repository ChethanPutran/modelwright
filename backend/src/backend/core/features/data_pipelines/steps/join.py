"""The Join step: the rows of two inputs matched on key columns, side by side (a table join).

The first input connected is the left side. Key values match as the table steps compare them: numbers as numbers
(``1`` matches ``1.0`` and ``"1"``), anything else as text; an empty key matches nothing. A left row with several
matches gives one row per match.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import (
    StepDef,
    StepResult,
    StepSettings,
    as_number,
    opt,
    split_names,
)

SIDES = 2  # a join's inputs


class JoinSettings(StepSettings):
    on: str = Field(
        default="",
        description="Rows match when they have equal values in these columns",
        json_schema_extra={"label": "Key columns", "type": "text", "columns": "many"},
    )
    keep: Literal["matched", "all_first"] = Field(
        default="matched",
        json_schema_extra={
            "label": "Keep",
            "type": "select",
            "options": [opt("matched", "Rows found in both"), opt("all_first", "Every row of the first input")],
        },
    )
    suffix: str = Field(
        default="_2",
        description="Added to a column of the second input that the first input also has",
        json_schema_extra={"label": "Suffix for repeated columns", "type": "text"},
    )


def _key(row: Row, names: list[str]) -> tuple[Any, ...] | None:
    values = []
    for name in names:
        cell = row.fields.get(name)
        if cell is None or (isinstance(cell, str) and not cell.strip()):
            return None
        number = as_number(cell)
        values.append(number if number is not None else str(cell))
    return tuple(values)


def _need_keys(node_id: str, names: list[str], rows: list[Row], side: str) -> None:
    present = {key for row in rows for key in row.fields}
    missing = [name for name in names if rows and name not in present]
    if missing:
        raise StepError(f"No column {', '.join(map(repr, missing))} in the {side} input", node_id, "on")


def run_join(node_id: str, s: JoinSettings, inputs: list[list[Row]], ctx: RunContext) -> StepResult:
    if len(inputs) != SIDES:
        raise StepError(f"A join takes two inputs; this one has {len(inputs)}", node_id)
    names = split_names(s.on)
    if not names:
        raise StepError("Enter the key columns", node_id, "on")
    left, right = inputs
    _need_keys(node_id, names, left, "first")
    _need_keys(node_id, names, right, "second")
    index: dict[tuple[Any, ...], list[Row]] = {}
    for row in right:
        key = _key(row, names)
        if key is not None:
            index.setdefault(key, []).append(row)
    out, matched = [], 0
    for row in left:
        ctx.checkpoint()
        key = _key(row, names)
        matches = index.get(key, []) if key is not None else []
        if not matches:
            if s.keep == "all_first":
                out.append(row)
            continue
        matched += 1
        for k, other in enumerate(matches):
            extra = {
                (column if column not in row.fields else f"{column}{s.suffix}"): value
                for column, value in other.fields.items()
                if column not in names
            }
            row_id = row.id if len(matches) == 1 else f"{row.id}~j{k}"
            out.append(Row(row_id, {**row.fields, **extra}, row.image or other.image, row.variant, row.audio or other.audio))
    return StepResult(out, outputs=f"{matched:,} of {len(left):,} rows matched")


STEPS = [
    StepDef(
        id="join",
        name="Join",
        category="transform",
        icon="joinCircles",
        description="Matches the rows of two inputs on key columns and puts their columns side by side; the first "
        "input you connect is the first side.",
        settings=JoinSettings,
        run_inputs=run_join,
        summary=lambda s: f"on {s.on or '?'}" + (" · every first row" if s.keep == "all_first" else ""),
    ),
]
