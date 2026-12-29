"""The generator kinds, by id, in the catalog's order: the rule-based ones built in, then those of plugins.

Plugins of kind ``generator`` add kinds (``register_kind``), such as the ones that use a model
(``plugins/modelwright-datagen``). A kind without a ``generate`` function is listed as coming soon.
"""

from __future__ import annotations

from collections.abc import Callable

from backend.core.engines.data_generation.kinds import image, tabular, text, timeseries
from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings

GENERATOR_KINDS: dict[str, GeneratorKind] = {
    kind.id: kind for module in (tabular, timeseries, image, text) for kind in module.KINDS
}


def register_kind(kind: GeneratorKind) -> Callable[[], None]:
    """Add a generator kind (a plugin's); returns the undo. A taken id is refused."""
    if kind.id in GENERATOR_KINDS:
        raise ValueError(f"generator kind {kind.id!r} is already registered")
    GENERATOR_KINDS[kind.id] = kind

    def undo() -> None:
        GENERATOR_KINDS.pop(kind.id, None)

    return undo


__all__ = ["GENERATOR_KINDS", "GeneratorKind", "KindSettings", "register_kind"]
