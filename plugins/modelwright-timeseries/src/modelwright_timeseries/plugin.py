"""The plugin's entry point (group ``modelwright.plugins``): the time-series data type, the forecaster templates and a
sample, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_timeseries import content
from modelwright_timeseries.modality import TIMESERIES
from modelwright_timeseries.templates import forecaster_templates


def register(context: PluginContext) -> None:
    context.register_modality(TIMESERIES)
    context.register_content(
        pipeline_templates=content.PIPELINE_TEMPLATES,
        graph_templates=forecaster_templates(),
        samples=content.SAMPLES,
        modality_labels=content.MODALITY_LABELS,
    )
