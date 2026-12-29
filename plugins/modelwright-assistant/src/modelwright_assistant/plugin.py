"""The plugin's entry point (group ``modelwright.plugins``): the work behind the core's ``/assistant`` routes."""

from __future__ import annotations

from backend.core.features.assistant import ASSISTANT
from backend.core.features.plugins.context import PluginContext
from backend.core.platform.features import Feature
from modelwright_assistant.service import make_service


def register(context: PluginContext) -> None:
    context.register_feature(Feature(ASSISTANT, "Assistant", make_service))
