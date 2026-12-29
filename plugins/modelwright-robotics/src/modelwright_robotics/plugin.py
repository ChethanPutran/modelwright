"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the simulated robots (the block pusher: a two-joint arm with two cameras that follows instructions;
the rl plugin's stages can train on it too) and six stages: "Record demonstrations" (a scripted or random robot,
every step with its pictures and instruction), "Import LeRobot dataset" (a LeRobot dataset folder as demonstrations),
"Learn from demonstrations" (behaviour cloning, ACT, Diffusion Policy, flow matching or a small VLA), "Fine-tune
SmolVLA" (a published vision-language-action model, on a GPU), "Learn world model" (a robot learns
what its actions lead to and plans with it) and "Evaluate robot policy" (success in simulation under seen and new conditions); and its content: ready pipelines and samples in
the template gallery's "Robots" group, and the guided project "Robot apprentice".
Disabling the plugin removes them.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_robotics import content, evaluate, finetune, imagine, imitate, lerobot, record
from modelwright_robotics.envs import pusher


def register(context: PluginContext) -> None:
    context.register_environment(pusher.SPEC)
    context.register_stage(record.stage())
    context.register_stage(lerobot.stage())
    context.register_stage(imitate.stage())
    context.register_stage(finetune.stage())
    context.register_stage(imagine.stage())
    context.register_stage(evaluate.stage())
    context.register_content(
        pipeline_templates=content.PIPELINE_TEMPLATES,
        samples=content.SAMPLES,
        guides=content.GUIDES,
        modality_labels=content.MODALITY_LABELS,
    )
