"""The plugin's entry point (group ``modelwright.plugins``): the graph data type, the graph network components, the
graph templates, a sample and the guided project "Lights out", all under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_graph import content, guided_grids
from modelwright_graph.components import graph_components
from modelwright_graph.modality import GRAPH
from modelwright_graph.templates import graph_templates


def register(context: PluginContext) -> None:
    context.register_modality(GRAPH)
    context.register_components(graph_components())
    context.register_content(
        pipeline_templates=content.PIPELINE_TEMPLATES,
        graph_templates=graph_templates(),
        samples=content.SAMPLES,
        guides=[guided_grids.GUIDE],
        modality_labels=content.MODALITY_LABELS,
    )
