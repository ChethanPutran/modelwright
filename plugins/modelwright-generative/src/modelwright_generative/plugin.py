"""The plugin's entry point (group ``modelwright.plugins``): the training programs of generative models with their components,
templates and samples and the guided project "Galaxy painter", under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_generative import components, components_flow, components_tokens, guided_galaxies
from modelwright_generative.evaluate import EVALUATOR
from modelwright_generative.pipelines import PIPELINE_TEMPLATES
from modelwright_generative.programs import PROGRAMS
from modelwright_generative.samples import SAMPLES
from modelwright_generative.templates import picture_templates
from modelwright_generative.templates_multimodal import multimodal_templates


def register(context: PluginContext) -> None:
    for program in PROGRAMS:
        context.register_training_program(program)
    context.register_evaluator(EVALUATOR)
    context.register_components(
        [
            *components.generative_components(),
            *components_flow.flow_components(),
            *components_tokens.token_components(),
        ],
        [*components.CATEGORIES, *components_flow.CATEGORIES],
    )
    context.register_content(
        pipeline_templates=PIPELINE_TEMPLATES,
        graph_templates=[*picture_templates(), *multimodal_templates()],
        samples=SAMPLES,
        guides=[guided_galaxies.GUIDE],
    )
