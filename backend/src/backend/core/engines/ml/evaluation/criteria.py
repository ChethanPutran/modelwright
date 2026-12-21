"""Pass criteria of an evaluation step: ``accuracy >= 0.9, macro_f1 >= 0.85`` checked against the step's metrics.

A criterion is ``<metric> <op> <number>`` with ``>=  <=  >  <  ==  !=``; criteria are separated by commas, semicolons or
new lines. A metric the evaluation did not compute fails its criterion (say so rather than pass silently). Pure: no
engine imports, so the config validates the text and the handler checks the result with the same parser.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping
from typing import Any

OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}
_CRITERION = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
_SEPARATORS = re.compile(r"[,;\n]")


class CriteriaError(ValueError):
    """The criteria text cannot be read."""


def parse_criteria(text: str) -> list[tuple[str, str, float]]:
    """(metric, operator, target) for each criterion; an empty text has none. Raises CriteriaError naming the bad part."""
    out: list[tuple[str, str, float]] = []
    for part in _SEPARATORS.split(text or ""):
        if not part.strip():
            continue
        found = _CRITERION.match(part)
        if not found:
            raise CriteriaError(
                f"Cannot read the criterion {part.strip()!r}: write <metric> <op> <number>, e.g. accuracy >= 0.9"
            )
        out.append((found.group(1), found.group(2), float(found.group(3))))
    return out


def check_criteria(text: str, metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per criterion: metric, op, target, the measured value (None when not computed) and whether it passed."""
    rows = []
    for metric, op, target in parse_criteria(text):
        value = metrics.get(metric)
        number = value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        rows.append(
            {
                "metric": metric,
                "op": op,
                "target": target,
                "value": number,
                "passed": number is not None and OPS[op](float(number), target),
            }
        )
    return rows


def describe_failures(rows: list[dict[str, Any]], computed: list[str]) -> str:
    """A sentence listing the criteria that failed, and what was computed when a metric is missing."""
    parts = []
    for r in rows:
        if r["passed"]:
            continue
        if r["value"] is None:
            parts.append(f"{r['metric']} was not computed (this evaluation has: {', '.join(computed)})")
        else:
            parts.append(f"{r['metric']} is {r['value']}, wanted {r['op']} {r['target']:g}")
    return "; ".join(parts)
