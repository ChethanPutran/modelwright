"""The plugin's entry point (group ``modelwright.plugins``): the labeling tool behind the core's ``/labeling-tasks`` routes
and labeling jobs (D27 §4.2)."""

from __future__ import annotations

from backend.core.features.labeling import LABELING
from backend.core.features.plugins.context import PluginContext
from backend.core.platform.features import Feature
from modelwright_labeling.jobs import save_labels, score_items
from modelwright_labeling.service import LabelingService


def register(context: PluginContext) -> None:
    jobs = {"suggestions": score_items, "dataset_version": save_labels}
    context.register_feature(Feature(LABELING, "Labeling", LabelingService, jobs))
