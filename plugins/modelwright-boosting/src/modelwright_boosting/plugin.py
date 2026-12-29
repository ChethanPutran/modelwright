"""The plugin's entry point (group ``modelwright.plugins``): the XGBoost and LightGBM estimators, under the ids they had in
the core (D27 §7)."""

from __future__ import annotations

from backend.core.engines.model_studio.estimators import estimator_components
from backend.core.features.plugins.context import PluginContext
from modelwright_boosting.estimators import DEFINITIONS


def register(context: PluginContext) -> None:
    context.register_components(estimator_components(DEFINITIONS))
