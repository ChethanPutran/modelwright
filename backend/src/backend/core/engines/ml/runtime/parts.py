"""The base of a pipeline component (D29 §5). The server of an assembled model imports it inside its image, so the
module imports nothing from ``backend``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .values import ValueType


class Part:
    """The base of a component with no state; ``takes`` and ``gives`` are set by the subclass."""

    takes: Mapping[str, ValueType] = {}
    gives: Mapping[str, ValueType] = {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None
