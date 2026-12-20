"""``run_if`` gates: a step that runs only when an upstream step's output says so (D22 §4.7).

An expression is ``<step>.<output>`` (true when the output is truthy) or ``<step>.<output> <op> <value>`` with
``==  !=  <=  >=  <  >``. ``<step>`` is a step id or name; ``<output>`` is a key of its result, with dots for nested
values (``train.metrics.loss <= 2``). Pure: no engine imports.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping
from typing import Any

OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
}
_EXPR = re.compile(r"^\s*([^\s<>=!]+)\s*(?:(==|!=|<=|>=|<|>)\s*(.+?))?\s*$")


class GateError(ValueError):
    """The expression cannot be read, or names a step or output that does not exist."""


def _literal(text: str) -> Any:
    word = text.strip()
    if word.lower() in ("true", "false"):
        return word.lower() == "true"
    try:
        return float(word)
    except ValueError:
        return word.strip("'\"")


def _parse(expression: str) -> tuple[str, str, str | None, str | None]:
    """(step, output path, operator, value text); raises GateError when it is not an expression."""
    found = _EXPR.match(expression or "")
    if not found or "." not in found.group(1):
        raise GateError(f"Cannot read run_if {expression!r}: write <step>.<output> or <step>.<output> <= <value>")
    step, path = found.group(1).split(".", 1)
    return step, path, found.group(2), found.group(3)


def references(expression: str) -> str:
    """The step (id or name) the expression reads; raises GateError when it is not an expression."""
    return _parse(expression)[0]


def evaluate(expression: str, results: Mapping[str, Mapping[str, Any]]) -> tuple[bool, str]:
    """(whether the gate holds, a sentence saying why). ``results`` maps step ids and names to their results."""
    step, path, op, wanted = _parse(expression)
    if step not in results:
        raise GateError(f"run_if {expression!r} names step {step!r}, which has no result")
    value: Any = results[step]
    for part in path.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    name = f"{step}.{path}"
    if op is None or wanted is None:
        return bool(value), f"{name} is {value!r}"
    target = _literal(wanted)
    try:
        holds = bool(OPS[op](value, target))
    except TypeError:
        holds = False
    return holds, f"{name} is {value!r}, wanted {op} {target!r}"
