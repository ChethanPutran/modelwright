"""Analyse a built model: record it, turn it into MGIR, size it with the validator and count what binds.

The result has the ImportAnalysis fields of the API and, under ``package``, ``bindings``, ``weights_url`` and
``weights_format``, what the import job needs.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from backend.core.engines.model_import.builders import BuiltModel
from backend.core.engines.model_import.config import MODEL_IMPORT
from backend.core.engines.model_import.errors import ModelImportError
from backend.core.engines.model_import.graph import BuiltGraph, build
from backend.core.engines.model_import.tracer import record
from backend.core.engines.model_import.weights import binding_names, binding_options
from backend.core.engines.model_studio.config import MODEL_STUDIO
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.trainability import node_backing
from backend.core.engines.model_studio.validator import analyze, report

LINEAR = "core.nn.Linear@1"
MIN_BLOCKS = 2
MAX_MERGE_ROUNDS = 6  # parent levels tried for library modules that cannot be replayed alone
INTERNAL_KEYS = ("package", "bindings", "weights_url", "weights_format")


def head_width(package: dict[str, Any]) -> int | None:
    """Classes of a graph's head: ``out_features`` of the Linear that feeds its first output, else None."""
    try:
        _, definition = ModelPackage.model_validate(package).main_definition()
    except ValueError:
        return None
    if not definition.outputs:
        return None
    wanted = f"$out:{definition.outputs[0].name}"
    source = next((e.src.split(":", 1)[0] for e in definition.edges if e.dst == wanted), None)
    node = next((n for n in definition.nodes if n.id == source and n.op == LINEAR), None)
    width = node.params.get("out_features") if node is not None else None
    return width if isinstance(width, int) else None


def _replace_head(graph: BuiltGraph, classes: int) -> str | None:
    head = graph.head
    if head is None or head["params"].get("out_features") == classes:
        return None
    before = head["params"]["out_features"]
    head["params"]["out_features"] = classes
    head.pop("shares", None)
    for key in [k for k in graph.bindings if k.split(".", 1)[0] == head["id"]]:
        del graph.bindings[key]
    return f"The {before}-class head is replaced by a {classes}-class head, as in the target graph."


def _structure_note(module: nn.Module, nodes: int) -> str:
    """'12 layer blocks' from the longest ModuleList, else the node count."""
    longest = max(
        ((name, len(m)) for name, m in module.named_modules() if isinstance(m, nn.ModuleList)),
        key=lambda item: item[1],
        default=None,
    )
    if longest is None or longest[1] < MIN_BLOCKS:
        return f"{nodes} graph nodes"
    return f"{longest[1]} {longest[0].rsplit('.', 1)[-1]} blocks"


def _opaque_note(graph: BuiltGraph) -> str:
    library = (
        f" {graph.library_nodes} part(s) are library modules (rebuilt from their class: they train and their weights "
        "bind, but their inside is not shown)."
        if graph.library_nodes
        else ""
    )
    if not graph.opaque_nodes:
        return "Every part maps to a component or a library module: everything trains." + library
    parts = ", ".join(f"{count} × `{name}`" for name, count in graph.opaque_classes.most_common())
    hidden = (
        f" {graph.hidden_edges} connection(s) into them cannot be drawn and are left out." if graph.hidden_edges else ""
    )
    return (
        f"These become opaque `external` nodes: {parts}. You can move, connect and replace them, but not edit "
        f"inside, and they do not train.{hidden} Everything else is editable.{library}"
    )


def _parent(module: nn.Module, path: str) -> str | None:
    """The nearest enclosing module of ``path`` that can be one node: not a container, not the model itself."""
    modules = dict(module.named_modules())
    while "." in path:
        path = path.rsplit(".", 1)[0]
        if not isinstance(modules.get(path), nn.ModuleList | nn.ModuleDict | nn.Sequential):
            return path
    return None


def trace_graph(built: BuiltModel) -> BuiltGraph:
    """Record and build the graph. A library module whose call cannot be replayed alone (it takes a mask or a table
    computed outside the graph, or a second output is used) is recorded again as part of its parent, up to
    ``MAX_MERGE_ROUNDS`` times."""
    forced: frozenset[str] = frozenset()
    for _ in range(MAX_MERGE_ROUNDS):
        try:
            trace = record(built.module, built.inputs, forced)
        except (RuntimeError, TypeError, ValueError) as exc:  # the forward cannot run on meta tensors (ISS-0241)
            raise ModelImportError(f"{built.name} cannot be traced without its weights: {exc}") from exc
        try:
            graph = build(trace, built.dims, built.name)
        except ValueError as exc:
            raise ModelImportError(str(exc)) from exc
        parents = {p for p in (_parent(built.module, path) for path in graph.retry_parents) if p}
        parents = (parents | graph.retry_modules) - forced
        if not parents:
            return graph
        forced = forced | parents
    return graph


def analyse(built: BuiltModel, target_classes: int | None = None) -> dict[str, Any]:
    """Record ``built`` on the meta device and describe how it imports; runs in a worker thread."""
    graph = trace_graph(built)
    nodes = len(graph.package["definitions"]["Model"]["nodes"])
    if nodes > MODEL_STUDIO.max_nodes:
        raise ModelImportError(f"The model has {nodes} graph nodes; graphs are limited to {MODEL_STUDIO.max_nodes}")
    head = _replace_head(graph, target_classes) if target_classes else None
    package = ModelPackage.model_validate(graph.package)
    summary = report(analyze(package))["summary"]
    listed = []
    for node in package.main_definition()[1].nodes:
        backing, note = node_backing(node)
        listed.append({"id": node.id, "label": node.label, "backing": backing, "note": note})
    parameters = dict(built.module.named_parameters())
    bound = {name for b in graph.bindings.values() for name in (*binding_names(b), *binding_options(b).get("also", []))}
    unbound = [name for name in parameters if name not in bound]
    return {
        "model_class": built.model_class,
        "note": built.note,
        "graph_nodes": nodes,
        "structure_note": _structure_note(built.module, nodes),
        "weights_bindable": len(parameters) - len(unbound),
        "weights_total": len(parameters),
        "parameters": sum(p.numel() for p in parameters.values()),
        "training_bytes_estimate": summary.get("training_bytes_estimate"),
        "visual_nodes": graph.visual_nodes,
        "opaque_nodes": graph.opaque_nodes,
        "library_nodes": graph.library_nodes,
        "opaque_note": _opaque_note(graph),
        "nodes": listed,
        "unbound_weights": unbound[: MODEL_IMPORT.max_unbound_listed],
        "head_replacement": head,
        "requires_remote_code": False,
        "package": graph.package,
        "bindings": graph.bindings,
        "weights_url": built.weights_url,
        "weights_format": built.weights_format,
    }


def public(result: dict[str, Any]) -> dict[str, Any]:
    """The ImportAnalysis fields of a stored result."""
    return {k: v for k, v in result.items() if k not in INTERNAL_KEYS}
