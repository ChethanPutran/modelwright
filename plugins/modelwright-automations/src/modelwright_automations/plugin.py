"""The plugin's entry point (group ``modelwright.plugins``): the work behind the core's ``/automations`` routes and its
scheduler."""

from __future__ import annotations

from backend.core.features.automations import AUTOMATIONS
from backend.core.features.plugins.context import PluginContext
from backend.core.platform.features import Feature
from modelwright_automations.service import AutomationService


def register(context: PluginContext) -> None:
    context.register_feature(Feature(AUTOMATIONS, "Automations", AutomationService))
