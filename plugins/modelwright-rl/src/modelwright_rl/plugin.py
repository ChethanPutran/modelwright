"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the environments (a gridworld, the rover world, and Gymnasium's when it is installed) and the
"Record episodes" stage, which saves the episodes of a scripted or random policy as a dataset. Disabling the plugin
removes them.
"""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_rl import generate
from modelwright_rl.envs import gridworld, gymnasium_env, rover

ENVIRONMENTS = (gridworld.SPEC, rover.SPEC, gymnasium_env.SPEC)


def register(context: PluginContext) -> None:
    for spec in ENVIRONMENTS:
        context.register_environment(spec)
    context.register_stage(generate.stage())
