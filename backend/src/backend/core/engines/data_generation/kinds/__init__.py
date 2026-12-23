"""The generator kinds, by id, in the catalog's order. Kinds without a ``generate`` function are listed as coming soon."""

from __future__ import annotations

from backend.core.engines.data_generation.kinds import (
    diffusion,
    fitted_table,
    image,
    llm_text,
    speech,
    tabular,
    text,
    timeseries,
)
from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings

GENERATOR_KINDS: dict[str, GeneratorKind] = {
    kind.id: kind for module in (tabular, fitted_table, timeseries, image, diffusion, speech, text, llm_text) for kind in module.KINDS
}

__all__ = ["GENERATOR_KINDS", "GeneratorKind", "KindSettings"]
