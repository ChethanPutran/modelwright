"""The plugin's entry point (group ``modelwright.plugins``): the point-cloud data type and the point-cloud components,
under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_3d.components import CATEGORIES, point_cloud_components
from modelwright_3d.modality import POINT_CLOUD


def register(context: PluginContext) -> None:
    context.register_modality(POINT_CLOUD)
    context.register_components(point_cloud_components(), CATEGORIES)
