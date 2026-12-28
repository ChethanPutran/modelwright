"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the environments (a gridworld, the rover world, and Gymnasium's when it is installed); four stages:
"Record episodes" (the episodes of a scripted or random policy, as a dataset), "Train policy" (DQN, PPO or SAC, the
policy a Model Studio graph), "Learn from episodes" (behaviour cloning, offline) and "Evaluate policy" (over seeds and
variations); and ready pipelines with samples and the guided project Rover rescue, in the template gallery's
"Agents" group. Disabling the plugin removes them.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_rl import content, evaluate, generate, offline, train
from modelwright_rl.envs import gridworld, gymnasium_env, rover

ENVIRONMENTS = (gridworld.SPEC, rover.SPEC, gymnasium_env.SPEC)


def register(context: PluginContext) -> None:
    for spec in ENVIRONMENTS:
        context.register_environment(spec)
    context.register_stage(generate.stage())
    context.register_stage(train.stage())
    context.register_stage(offline.stage())
    context.register_stage(evaluate.stage())
    context.register_content(
        pipeline_templates=content.PIPELINE_TEMPLATES,
        samples=content.SAMPLES,
        guides=content.GUIDES,
        modality_labels=content.MODALITY_LABELS,
    )
