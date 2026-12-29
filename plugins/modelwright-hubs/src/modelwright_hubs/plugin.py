"""The plugin's entry point (group ``modelwright.plugins``): dataset hubs of the Data sources screen, under the ids they had
in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_hubs.connectors import HUBS


def register(context: PluginContext) -> None:
    for hub in HUBS:
        context.register_connector(hub)
