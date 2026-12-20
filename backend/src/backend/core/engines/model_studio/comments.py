"""What the graph comment threads need from a graph: the current label of each node (ISS-0292).

The comments themselves live in the generic comment store (``core/features/collaboration``); this module only reads
the working copy's nodes so a thread can be pinned to a node that exists and show that node's current label.
"""

from __future__ import annotations

from backend.core.engines.model_studio.diff import node_label
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.store import ModelGraphStore


def node_labels(graphs: ModelGraphStore, graph_id: str) -> dict[str, str]:
    """Node uid (or id) -> current label, over every definition of the working copy."""
    package = ModelPackage.model_validate(graphs.get(graph_id)["package"])
    return {
        node.uid or node.id: node_label(node)
        for definition in package.definitions.values()
        for node in definition.nodes
    }
