"""The plugin's entry point (group ``modelwright.plugins``): the work behind the core's ``/federated-jobs`` routes."""

from __future__ import annotations

from backend.core.features.federated import FEDERATED
from backend.core.features.plugins.context import PluginContext
from backend.core.platform.features import Feature
from modelwright_federated.service import FederatedService


def register(context: PluginContext) -> None:
    context.register_feature(Feature(FEDERATED, "Federated learning", FederatedService))
