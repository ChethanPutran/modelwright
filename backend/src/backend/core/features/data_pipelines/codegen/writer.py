"""What a framework's Code view is made of: a ``CodeWriter`` (its prelude and one ``StepCode`` per step it runs) and
the helpers the writers share.

A ``StepCode`` gets the step's parsed settings, the variable holding its input and the variable to assign, and
returns lines of code. It raises ``StepError`` when the settings are not complete (no column chosen); the script
shows the message as a comment instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.core.features.data_pipelines.rows import StepError
from backend.core.features.data_pipelines.steps.base import as_number, split_names

StepCode = Callable[[Any, str, str], list[str]]


@dataclass(frozen=True)
class CodeWriter:
    """A framework's code: ``prelude`` (imports and helpers) heads the script; ``steps`` maps a step id to its code.

    ``variable`` prefixes the name of each step's result (``df_filter``).
    """

    prelude: str
    steps: Mapping[str, StepCode] = field(default_factory=dict)
    variable: str = "df"


def required(value: str, what: str = "column") -> str:
    """A setting the step needs; empty is a StepError the script shows as a comment."""
    if not value.strip():
        raise StepError(f"Enter the {what}")
    return value.strip()


def names(text: str) -> list[str]:
    """A comma-separated setting as a list of names."""
    return split_names(text)


def literal(value: str) -> str:
    """A setting's value as Python source: a number when it reads as one (as the steps compare), else text."""
    number = as_number(value)
    if number is None or not math.isfinite(number):
        return repr(value)
    return repr(int(number)) if number.is_integer() and "." not in value and "e" not in value.lower() else repr(number)
