"""Model Studio templates for graphs (networks): one answer per node, and one per graph.

Both train with the ``records`` program on records with a row of numbers per node (``x``), the links (``edges``) and a
target, with ``input_map=adj:edges|mask:x``. Same form as the others: static MGIR packages."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_language import _Graph

WIDTH, HEADS, NODES, NODE_FEATURES = 32, 4, 24, 2
ROUNDS = 3  # rounds of messages: how many links away a node can hear


def _inputs(*names: str) -> list[dict[str, Any]]:
    shapes = {"x": ["B", NODES, NODE_FEATURES], "adj": ["B", NODES, NODES], "mask": ["B", NODES]}
    return [{"name": name, "type": {"dtype": "float32", "shape": shapes[name]}} for name in names]


_SYMBOLS = {"B": {"kind": "batch", "min": 1, "example": 8}}


def node_classifier() -> dict[str, Any]:
    """Graph attention: every round a node listens to its neighbours, then each node gets a class."""
    g = _Graph(
        "graph_node_classifier",
        f"Graph attention network (GATv2) that answers for every node: {ROUNDS} rounds in which each node takes a "
        "weighted sum over its neighbours and adds it to what it knows. After that many rounds a node has heard from "
        f"nodes that many links away. Up to {NODES} nodes with {NODE_FEATURES} numbers each. Train with the records "
        "program on records with x (a row per node), edges and a list of labels; input_map=adj:edges.",
        _inputs("x", "adj"),
        _SYMBOLS,
    )
    x = g.add("embed", "core.nn.Linear@1", {"in_features": NODE_FEATURES, "out_features": WIDTH}, {"x": "$in:x"})
    listen = {"in_features": WIDTH, "head_features": WIDTH // HEADS, "heads": HEADS}
    for i in range(1, ROUNDS + 1):
        y = g.add(f"norm{i}", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
        y = g.add(f"listen{i}", "pack.gnn.GraphAttention@1", listen, {"x": y, "adj": "$in:adj"})
        y = g.add(f"act{i}", "core.act.ReLU@1", {}, {"x": y})
        x = g.add(f"keep{i}", "core.math.add@1", {}, {"a": x, "b": y})
    x = g.add("final_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    return g.package({"logits": g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": 2}, {"x": x})})


def graph_transformer() -> dict[str, Any]:
    """A GIN layer that counts neighbours, two graph Transformer layers, and one class per graph."""
    g = _Graph(
        "graph_transformer",
        "Graph Transformer that answers for a whole graph: a GIN layer first counts what each node's neighbours are, "
        "then every node attends to every other one, knowing how many links lie between them, and the nodes' average "
        f"is classified. Up to {NODES} nodes with {NODE_FEATURES} numbers each. Train with the records program on "
        "records with x (a row per node), edges and a label; input_map=adj:edges|mask:x.",
        _inputs("x", "adj", "mask"),
        _SYMBOLS,
    )
    links = {"adj": "$in:adj"}
    count = {"in_features": NODE_FEATURES, "out_features": WIDTH}
    x = g.add("neighbours", "pack.gnn.GraphIsomorphism@1", count, {"x": "$in:x", **links})
    layer = {"dim": WIDTH, "heads": HEADS, "hidden": 2 * WIDTH}
    for i in (1, 2):
        x = g.add(f"layer{i}", "pack.gnn.GraphTransformerLayer@1", layer, {"x": x, **links, "mask": "$in:mask"})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    x = g.add("readout", "pack.gnn.GraphReadout@1", {}, {"x": x, "mask": "$in:mask"})
    return g.package({"logits": g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": 2}, {"x": x})})


def graph_templates() -> list[dict[str, Any]]:
    return [
        {
            "id": "graph_node_classifier",
            "name": "Graph attention network (nodes)",
            "modality": "graph",
            "task": "Node classification",
            "task_id": "classification",
            "description": "A class for every node of a network, from messages passed along its links.",
            "rank": 1,
            "package": node_classifier(),
        },
        {
            "id": "graph_transformer",
            "name": "Graph Transformer",
            "modality": "graph",
            "task": "Graph classification",
            "task_id": "classification",
            "description": "A class for a whole network; every node attends to every other, knowing the distance.",
            "rank": 1,
            "package": graph_transformer(),
        },
    ]
