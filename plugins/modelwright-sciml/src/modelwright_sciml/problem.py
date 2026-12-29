"""A problem a physics-informed network solves: an equation, where it holds, and what is known at its edges and start.

Everything a user types is an expression read by ``expressions``. The folder a network is trained on holds it as
``problem.json``.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from modelwright_sciml.expressions import Expression, parse, parse_equation
from modelwright_sciml.systems import System

PROBLEM_FILE = "problem.json"
UNKNOWN = "u"
TIME = "t"
SECOND_IN_TIME = 2


class Problem(BaseModel):
    model_config = ConfigDict(ignored_types=(cached_property,))

    equation: str = Field(description="such as u_t = alpha*u_xx; the unknown is u")
    coordinates: dict[str, tuple[float, float]] = Field(description="the range of x, y and t (those it has)")
    coefficients: dict[str, float] = Field(default_factory=dict)
    boundary: str = Field("0", description="u at the edges of x and y; empty when nothing is known there")
    initial: str = Field("", description="u when t starts")
    initial_rate: str = Field("0", description="u_t when t starts, for equations with u_tt")
    system: str = Field("", description="the built-in system it is, whose solver can check it")

    @model_validator(mode="after")
    def _readable(self) -> Problem:
        clash = {UNKNOWN, "pi", *self.coordinates} & set(self.coefficients)
        if clash:
            raise ValueError(f"{sorted(clash)[0]!r} cannot be the name of a coefficient")
        _ = self.residual  # raises EquationError, a ValueError, when it cannot be read
        if self.has_time and not self.initial.strip():
            raise ValueError("the equation has time t, so give u at the start (Start), such as sin(pi*x)")
        if not self.has_time and not self.boundary.strip():
            raise ValueError("without a boundary value the equation has no single solution")
        for text, names in ((self.boundary, [*self.space, *([TIME] if self.has_time else [])]),
                            (self.initial, self.space), (self.initial_rate, self.space)):  # fmt: skip
            if text.strip():
                parse(text, names)
        return self

    @cached_property
    def _parsed(self) -> tuple[Expression, frozenset[str]]:
        return parse_equation(self.equation, UNKNOWN, list(self.coordinates), list(self.coefficients))

    @property
    def residual(self) -> Expression:
        return self._parsed[0]

    @property
    def derivatives(self) -> frozenset[str]:
        return self._parsed[1]

    @property
    def has_time(self) -> bool:
        return TIME in self.coordinates

    @property
    def space(self) -> list[str]:
        return [c for c in self.coordinates if c != TIME]

    @property
    def names(self) -> list[str]:
        """The coordinates in the order of a network's inputs: space, then time."""
        return [*self.space, *([TIME] if self.has_time else [])]

    @property
    def second_in_time(self) -> bool:
        return any(d.count(TIME) >= SECOND_IN_TIME for d in self.derivatives)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / PROBLEM_FILE).write_text(self.model_dump_json(indent=2), encoding="utf-8")


def read(folder: Path) -> Problem:
    path = folder / PROBLEM_FILE
    if not path.is_file():
        raise ValueError(f"{folder} holds no equation ({PROBLEM_FILE}): use a Simulate physics step of a field, not of a "
                         "pendulum")  # fmt: skip
    return Problem.model_validate(json.loads(path.read_text(encoding="utf-8")))


def of_system(system: System, coefficients: dict[str, float], start: str, duration: float) -> Problem:
    return Problem(
        equation=system.laws[0], coordinates={**system.space, TIME: (0.0, duration)}, coefficients=coefficients,
        initial=start, system=system.id,
    )  # fmt: skip
