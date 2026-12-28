"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the training program ``physics_informed`` (any Model Studio graph, with a loss made of its own
derivatives), an evaluator for the plugin's models, five stages ("Simulate physics", "Solve an equation", "Learn a
simulator", "Learn the laws of motion", "Evaluate physics model") and its content: ready pipelines and samples in the
template gallery's "Physics" group, and the guided project "Mystery metal". Disabling the plugin removes them.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_sciml import content, evaluate, learn_dynamics, learn_operator, pinn, simulate, solve


def register(context: PluginContext) -> None:
    context.register_training_program(pinn.SPEC)
    context.register_evaluator(evaluate.EVALUATOR)
    context.register_stage(simulate.stage())
    context.register_stage(solve.stage())
    context.register_stage(learn_operator.stage())
    context.register_stage(learn_dynamics.stage())
    context.register_stage(evaluate.stage())
    context.register_content(
        pipeline_templates=content.PIPELINE_TEMPLATES,
        samples=content.SAMPLES,
        guides=content.GUIDES,
        modality_labels=content.MODALITY_LABELS,
    )
