"""Equations typed by a user, read safely.

The text (``u_t = alpha*(u_xx + u_yy)``, ``sin(pi*x)``) is parsed into a syntax tree and only the parts of arithmetic
are accepted: numbers, known names, ``+ - * / **`` and a few functions of one value. Nothing is ever passed to ``eval``:
``Expression.evaluate`` walks the tree itself, on numpy arrays or torch tensors. A derivative is written as the
unknown, an underscore and the coordinates it is taken by: ``u_xx``, ``u_t``, ``u_xy``.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

MAX_LENGTH = 1000  # characters
MAX_EXPONENT = 8
MAX_ORDER = 4  # of a derivative
FUNCTIONS = ("sin", "cos", "tan", "tanh", "exp", "log", "sqrt", "abs")
CONSTANTS = {"pi": math.pi}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(_[A-Za-z0-9]+)?")
_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)


class EquationError(ValueError):
    """An equation that cannot be read; the message says what to change."""


@dataclass(frozen=True)
class Expression:
    text: str
    tree: ast.expr
    names: frozenset[str]  # every name it uses, functions and constants left out

    def evaluate(self, values: Mapping[str, Any], functions: Any) -> Any:
        """Its value with ``values`` for its names; ``functions`` is ``numpy`` or ``torch``."""
        try:
            return _walk(self.tree, values, functions)
        except (OverflowError, ZeroDivisionError) as exc:
            raise EquationError(f"{self.text!r} has no finite value: {exc}") from exc


def _walk(node: ast.expr, values: Mapping[str, Any], functions: Any) -> Any:
    if isinstance(node, ast.Constant):
        return float(node.value)  # type: ignore[arg-type]  # _check let only numbers through
    if isinstance(node, ast.Name):
        return CONSTANTS[node.id] if node.id in CONSTANTS else values[node.id]
    if isinstance(node, ast.UnaryOp):
        value = _walk(node.operand, values, functions)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Call):
        value, name = _walk(node.args[0], values, functions), node.func.id  # type: ignore[attr-defined]
        if isinstance(value, float):  # a plain number: torch's functions take tensors only
            return abs(value) if name == "abs" else getattr(math, name)(value)
        return getattr(functions, name)(value)
    assert isinstance(node, ast.BinOp)
    left, right = _walk(node.left, values, functions), _walk(node.right, values, functions)
    if isinstance(node.op, ast.Add):
        return left + right
    if isinstance(node.op, ast.Sub):
        return left - right
    if isinstance(node.op, ast.Mult):
        return left * right
    if isinstance(node.op, ast.Div):
        return left / right
    return left**right


def _number(node: ast.expr) -> float | None:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _number(node.operand)
        return None if value is None else -value
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)  # type: ignore[arg-type]
    return None


def _check(node: ast.AST, allowed: Collection[str], found: set[str]) -> None:
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float) or not math.isfinite(float(node.value)):  # type: ignore[arg-type]
            raise EquationError(f"{node.value!r} is not a number")
    elif isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return
        if node.id not in allowed:
            raise EquationError(
                f"unknown name {node.id!r}; this text may use {', '.join(sorted(allowed)) or 'numbers'}"
            )
        found.add(node.id)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        _check(node.operand, allowed, found)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, _OPERATORS):
        if isinstance(node.op, ast.Pow):
            exponent = _number(node.right)
            if exponent is None or abs(exponent) > MAX_EXPONENT:
                raise EquationError(f"an exponent must be a number up to {MAX_EXPONENT}; use exp() for others")
        _check(node.left, allowed, found)
        _check(node.right, allowed, found)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise EquationError(f"unknown function; use one of {', '.join(FUNCTIONS)}")
        if len(node.args) != 1 or node.keywords:
            raise EquationError(f"{node.func.id}() takes one value")
        _check(node.args[0], allowed, found)
    else:
        raise EquationError("only numbers, names, + - * / **, brackets and functions of one value can be used")


def parse(text: str, allowed: Collection[str]) -> Expression:
    """``text`` as an expression over the ``allowed`` names; EquationError otherwise. ``^`` means ``**``."""
    cleaned = text.strip().replace("^", "**")
    if not cleaned:
        raise EquationError("the expression is empty")
    if len(cleaned) > MAX_LENGTH:
        raise EquationError(f"the expression is longer than {MAX_LENGTH} characters")
    found: set[str] = set()
    try:
        tree = ast.parse(cleaned, mode="eval").body
        _check(tree, allowed, found)
    except (SyntaxError, RecursionError, MemoryError, OverflowError) as exc:
        raise EquationError(f"cannot read {text.strip()[:80]!r}: check its brackets and operators") from exc
    return Expression(cleaned, tree, frozenset(found))


def derivative(name: str, unknown: str, coordinates: Collection[str]) -> str | None:
    """The coordinates ``name`` differentiates the unknown by (``u_xx`` -> ``xx``), sorted; None if it does not."""
    head, _, by = name.partition("_")
    if head != unknown or not by or any(c not in coordinates for c in by):
        return None
    return "".join(sorted(by))


def parse_equation(
    text: str, unknown: str, coordinates: Collection[str], coefficients: Collection[str]
) -> tuple[Expression, frozenset[str]]:
    """``left = right`` as the expression ``left - right`` that a solution makes zero, and the derivatives it uses
    (each as its sorted coordinates). A text without ``=`` is taken to equal zero."""
    sides = text.split("=")
    if len(sides) > 2:  # noqa: PLR2004
        raise EquationError("write one equation with one = sign")
    whole = f"({sides[0]}) - ({sides[1]})" if len(sides) == 2 else sides[0]  # noqa: PLR2004
    if len(sides) == 2 and not all(s.strip() for s in sides):  # noqa: PLR2004
        raise EquationError("both sides of the = sign need something")
    names = {m.group(0) for m in _NAME.finditer(whole)}
    known = {n: by for n in names if (by := derivative(n, unknown, coordinates))}
    too_high = [n for n, by in known.items() if len(by) > MAX_ORDER]
    if too_high:
        raise EquationError(f"{too_high[0]} is a derivative of order above {MAX_ORDER}")
    expression = parse(whole, {unknown, *coordinates, *coefficients, *known})
    used = frozenset(known[n] for n in expression.names if n in known)
    if not used:
        raise EquationError(f"the equation has no derivative of {unknown}, such as {unknown}_{min(coordinates)}")
    return expression, used


def parse_numbers(text: str) -> dict[str, float]:
    """``alpha=0.1, c=2`` as numbers by name."""
    values: dict[str, float] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, sep, value = (s.strip() for s in part.partition("="))
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if not sep or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", name) or not math.isfinite(number):
            raise EquationError(f"write {part!r} as name=number, such as alpha=0.1")
        values[name] = number
    return values


def parse_domain(text: str) -> dict[str, tuple[float, float]]:
    """``x=0..1, t=0..2`` as the range of each coordinate (x, y and t, one letter each)."""
    ranges: dict[str, tuple[float, float]] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, sep, bounds = (s.strip() for s in part.partition("="))
        low, dots, high = bounds.partition("..")
        try:
            ends = (float(low), float(high))
        except ValueError:
            ends = (math.nan, math.nan)
        if (
            not sep
            or not dots
            or name not in ("x", "y", "t")
            or not ends[0] < ends[1]
            or not all(map(math.isfinite, ends))
        ):
            raise EquationError(f"write {part!r} as a range of x, y or t, such as x=0..1")
        ranges[name] = ends
    if not ranges:
        raise EquationError("give the range of each coordinate, such as x=0..1, t=0..1")
    return ranges
