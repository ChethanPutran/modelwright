"""The plugin's entry point (group ``modelwright.plugins``): the MLflow tracker."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from backend.core.platform.trackers import Tracker
from modelwright_mlflow.tracker import log_run


def register(context: PluginContext) -> None:
    context.register_tracker(Tracker("mlflow", "MLflow", log_run))
