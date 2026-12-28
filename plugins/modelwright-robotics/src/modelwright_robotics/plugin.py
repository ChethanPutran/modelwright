"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the simulated robots (the block pusher: a two-joint arm with two cameras that follows instructions;
the rl plugin's stages can train on it too) and two stages: "Record demonstrations" (a scripted or random robot, every
step with its pictures and instruction) and "Import LeRobot dataset" (a LeRobot dataset folder as demonstrations).
Disabling the plugin removes them.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_robotics import lerobot, record
from modelwright_robotics.envs import pusher


def register(context: PluginContext) -> None:
    context.register_environment(pusher.SPEC)
    context.register_stage(record.stage())
    context.register_stage(lerobot.stage())
