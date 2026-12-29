"""The plugin's entry point (group ``modelwright.plugins``): the generator kinds that fit or call a model, under the ids
they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_datagen import diffusion, fitted_table, llm_text, speech


def register(context: PluginContext) -> None:
    for module in (fitted_table, diffusion, speech, llm_text):
        for kind in module.KINDS:
            context.register_generator(kind)
