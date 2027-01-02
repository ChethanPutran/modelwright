"""The base of a pipeline component (D29 §5). The server of an assembled model imports it inside its image, so the
module imports nothing from ``backend``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .values import ValueType


class Part:
    """The base of a component with no state; ``takes`` and ``gives`` are set by the subclass."""

    takes: Mapping[str, ValueType] = {}
    gives: Mapping[str, ValueType] = {}

    def fit(self, examples: Iterable[dict[str, Any]]) -> None:
        """Learn from the training examples; iterate over them, since a streamed source cannot be indexed."""
        return None

    def size(self, types: Mapping[str, ValueType]) -> None:
        """A model's chance to shape itself from the values that reach it, such as the number of classes, before it is
        built. What it chooses belongs in ``state_dict``: evaluation and the server rebuild it from there."""
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None
