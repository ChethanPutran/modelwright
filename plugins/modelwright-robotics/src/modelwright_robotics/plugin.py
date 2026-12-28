"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the simulated robots (the block pusher: a two-joint arm with two cameras that follows instructions;
the rl plugin's stages can train on it too) and four stages: "Record demonstrations" (a scripted or random robot,
every step with its pictures and instruction), "Import LeRobot dataset" (a LeRobot dataset folder as demonstrations),
"Learn from demonstrations" (behaviour cloning, ACT, Diffusion Policy or flow matching) and "Evaluate robot policy"
(success in simulation under seen and new conditions).
Disabling the plugin removes them.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_robotics import evaluate, imitate, lerobot, record
from modelwright_robotics.envs import pusher


def register(context: PluginContext) -> None:
    context.register_environment(pusher.SPEC)
    context.register_stage(record.stage())
    context.register_stage(lerobot.stage())
    context.register_stage(imitate.stage())
    context.register_stage(evaluate.stage())
