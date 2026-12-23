"""What the Polars bridge and plugin frameworks' bridges (Spark) share: how a column of row values becomes one typed column, and how a value
that came out of a step is matched back to the value the row had before.

Rows hold Python values of any type; a Polars or Spark column holds one. A column whose values are all text, all whole
numbers, all floats or all booleans becomes that type and comes back unchanged. Any other column (text and numbers
mixed, lists, dicts, integers beyond 64 bits) is computed on as text and, where a step leaves a cell as it was,
the original value is put back (``restore``), so a step that does not touch a column never changes its values.
``result_rows`` turns a step's result records back into rows, the same way for both engines.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from backend.core.features.data_pipelines.rows import Row
from backend.core.features.data_pipelines.steps.base import NativeResult

POS = "__mw_pos__"  # the position of each row in the step's input; steps keep it so results map back to their rows
ORD = "__mw_ord__"  # frames without row order (Spark): a step that reorders rows writes the new order here
FILLED = "__mw_filled__"  # a step marks the cells that get ``NativeResult.filled`` here
SRC = "__mw_src__"  # a fused run of steps (``DataFramework.run_chain``): the row's position in the run's input
HIDDEN = frozenset({POS, ORD, FILLED, SRC})
# Text that Python reads as a number and that both engines parse the same way (decimal and scientific notation).
NUMBER_PATTERN = r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(?i:nan|inf|infinity)$"
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1


@dataclass(frozen=True)
class ColumnPlan:
    """The type a column of row values gets: ``kind`` is str, int, float or bool; ``view`` turns a row's value into
    the value as the frame holds it (None: the frame holds it exactly)."""

    kind: str
    view: Callable[[Any], Any] | None = None


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, default=str, sort_keys=True)
    return str(value)


def plan_column(values: list[Any]) -> ColumnPlan:
    kinds = {type(v) for v in values if v is not None}
    if not kinds or kinds == {str}:
        return ColumnPlan("str")
    if kinds == {bool}:
        return ColumnPlan("bool")
    if kinds == {int} and all(INT64_MIN <= v <= INT64_MAX for v in values if v is not None):
        return ColumnPlan("int")
    if kinds == {float}:
        return ColumnPlan("float")
    if kinds == {int, float}:
        return ColumnPlan("float", float)
    return ColumnPlan("str", as_text)


def column_values(rows: list[Any], name: str, plan: ColumnPlan) -> list[Any]:
    """A column of the rows as the frame holds it (None where a row has no such field)."""
    out = []
    for row in rows:
        value = row.fields.get(name)
        if value is not None and plan.view is not None:
            value = plan.view(value)
        out.append(value)
    return out


def column_order(rows: list[Any]) -> list[str]:
    """Every field name, in the order they first appear."""
    return list(dict.fromkeys(key for row in rows for key in row.fields))


def restore(plans: dict[str, ColumnPlan], name: str, new: Any, original: Any) -> Any:
    """The value a result cell gets: the row's own value when the step left the (text or float) view of it alone."""
    plan = plans.get(name)
    if plan is None or plan.view is None or original is None or new is None:
        return new
    return original if new == plan.view(original) else new


def result_rows(
    records: Iterable[dict[str, Any]], rows: list[Row], plans: dict[str, ColumnPlan], done: NativeResult
) -> list[Row]:
    """Rows from a step's result records (in order): each keeps the id, image and variant of the input row at its
    ``POS``; renamed and untouched cells get their original values back, marked cells the filled value. A row keeps
    only the fields it had: an empty cell of an input column the row did not have is left out (ISS-0558)."""
    out = []
    for record in records:
        source = rows[record[POS]]
        fields: dict[str, Any] = {}
        for name, value in record.items():
            if name not in HIDDEN:
                origin = done.renamed.get(name, name)
                if value is None and origin in plans and origin not in source.fields:
                    continue
                fields[name] = restore(plans, origin, value, source.fields.get(origin))
        if record.get(FILLED):
            fields.update(done.filled)
        out.append(Row(source.id, fields, source.image, source.variant))
    return out
