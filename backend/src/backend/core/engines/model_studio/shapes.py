"""Symbolic tensor types and the shape environment (d09 §6).

Dims are sympy expressions over positive integer symbols (``B``, ``T``, ...). Equalities that can be proven pass,
equalities refuted by a constant difference or by the symbols' example values fail with a witness, and the rest are
recorded as assumptions (warning ``W-SHAPE-101``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

FLOATING = frozenset({"float32", "float16", "bfloat16", "float64"})
INTEGRAL = frozenset({"int64", "int32", "int8", "uint8"})
DTYPES = sorted(FLOATING | INTEGRAL | {"bool"})


@dataclass
class Fix:
    """A machine-applicable fix the editor shows as a button."""

    label: str
    op: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "op": self.op}


class ShapeError(Exception):
    """A shape or dtype rule failed. ``code`` follows the d09 §11.2 catalogue."""

    def __init__(
        self,
        code: str,
        message: str,
        fixes: list[Fix] | None = None,
        port: str | None = None,
        *,
        title: str | None = None,
        actual: str | None = None,
        expected: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fixes = fixes or []
        self.port = port
        # Optional, for the problems list: a headline without the node prefix, and the input shape it got and needed.
        self.title = title
        self.actual = actual
        self.expected = expected


@dataclass(frozen=True)
class TensorType:
    dtype: str
    shape: tuple[sp.Expr, ...]

    @property
    def rank(self) -> int:
        return len(self.shape)

    def with_shape(self, shape: list[sp.Expr] | tuple[sp.Expr, ...], dtype: str | None = None) -> TensorType:
        return TensorType(dtype or self.dtype, tuple(sp.sympify(d) for d in shape))


@dataclass
class ShapeEnv:
    """Symbols, their example bindings and the assumptions made while inferring one graph."""

    examples: dict[sp.Symbol, int] = field(default_factory=dict)
    symbols: dict[str, sp.Symbol] = field(default_factory=dict)
    maxima: dict[sp.Symbol, int] = field(default_factory=dict)  # declared upper bounds (``T`` up to a block size)
    assumptions: list[tuple[str, str, str]] = field(default_factory=list)

    @classmethod
    def from_symbols(cls, decls: dict[str, Any], default_batch: int) -> ShapeEnv:
        env = cls()
        for name, decl in decls.items():
            sym = sp.Symbol(name, integer=True, positive=True)
            env.symbols[name] = sym
            example = getattr(decl, "example", None)
            if example is None and name == "B":
                example = default_batch
            if example is not None:
                env.examples[sym] = int(example)
            maximum = getattr(decl, "max", None)
            if maximum is not None:
                env.maxima[sym] = int(maximum)
        return env

    def upper_bound(self, expr: sp.Expr) -> int | None:
        """The largest value ``expr`` can take: its value when it is a number, a symbol's declared ``max``, else None."""
        value = sp.sympify(expr)
        if value.is_number:
            return int(value)
        if isinstance(value, sp.Symbol):
            return self.maxima.get(value)
        return None

    def symbol(self, name: str) -> sp.Symbol:
        if name not in self.symbols:
            self.symbols[name] = sp.Symbol(name, integer=True, positive=True)
        return self.symbols[name]

    def dim(self, value: int | str) -> sp.Expr:
        if isinstance(value, bool):
            raise ShapeError("E-SHAPE-001", f"Invalid dimension {value!r}")
        if isinstance(value, int):
            return sp.Integer(value)
        text = str(value).strip()
        if text.lstrip("-").isdigit():
            return sp.Integer(int(text))
        local = dict(self.symbols)
        for name in _identifiers(text):
            local.setdefault(name, self.symbol(name))
        try:
            return sp.sympify(text, locals={**local, "floor": sp.floor, "ceil": sp.ceiling})
        except (sp.SympifyError, TypeError, SyntaxError) as exc:
            raise ShapeError("E-SHAPE-001", f"Invalid dimension expression '{text}'") from exc

    def concrete(self, expr: sp.Expr) -> int | None:
        value = sp.sympify(expr).subs(self.examples)
        if value.is_number:
            return int(value)
        return None

    def equal(self, a: sp.Expr, b: sp.Expr, where: str) -> bool | None:
        """True if provably equal, False if refuted, None if assumed (and recorded)."""
        diff = sp.simplify(sp.sympify(a) - sp.sympify(b))
        if diff == 0:
            return True
        if not diff.free_symbols:
            return False
        av, bv = self.concrete(a), self.concrete(b)
        if av is not None and bv is not None and av != bv:
            return False
        self.assumptions.append((fmt_dim(a), fmt_dim(b), where))
        return None

    def numel(self, t: TensorType) -> int | None:
        total = 1
        for d in t.shape:
            v = self.concrete(d)
            if v is None:
                return None
            total *= v
        return total


def _identifiers(text: str) -> list[str]:
    return [m for m in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text) if m not in ("floor", "ceil")]


def fmt_dim(d: sp.Expr) -> str:
    return str(sp.simplify(d)).replace(" ", "")


def fmt_shape(t: TensorType) -> str:
    return "[" + ", ".join(fmt_dim(d) for d in t.shape) + "]"


def describe(env: ShapeEnv, t: TensorType) -> dict[str, Any]:
    """JSON view of a type: symbolic dims, example dims and a short label for edges."""
    example = [env.concrete(d) for d in t.shape]
    label = "×".join(str(v) if v is not None else fmt_dim(d) for v, d in zip(example, t.shape, strict=True))
    return {
        "dtype": t.dtype,
        "shape": [fmt_dim(d) for d in t.shape],
        "example": example,
        "label": f"[{label}]" if t.shape else "scalar",
    }
