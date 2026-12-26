"""A recorded trace (``tracer.record``) as an MGIR package, with the weight bindings of its nodes.

Every recorded call becomes one node: a library component when ``mapping`` has one that rebuilds it exactly and all
its tensor inputs come from the graph, otherwise an external node (``core.external.Module*``) that keeps its weight
count and recorded output type. Nodes whose results never reach a graph output are left out. A binding maps each
weight of a component node (``<node id>.<name>``, the generated module's ``state_dict`` key) to the original model's
key and shape, so the import can copy the weights.
"""

from __future__ import annotations

import keyword
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from backend.core.engines.model_import.families import INPUT, Step, Weight, expand
from backend.core.engines.model_import.library import call_template, class_path, constructor
from backend.core.engines.model_import.mapping import IDENTITY, PAIR, PASSTHROUGH, function_op, module_op
from backend.core.engines.model_import.tracer import GRAPH_INPUT, Call, Source, Trace
from backend.core.engines.model_studio.components import get_component
from backend.core.engines.model_studio.external import (
    BATCH_MARK,
    EXTRA_KEY,
    MAX_INPUTS,
    SEQUENCE_MARK,
    component_id,
    input_ports,
)
from backend.core.engines.model_studio.library_nodes import component_id as library_component_id
from backend.core.engines.model_studio.mgir import RESERVED_IDS

PATCH_DIM = 1  # the token axis of [B, N, D]
GAP = 110  # vertical spacing of the default layout, as the templates use
MAX_ID = 64
MAX_LABEL = 60


@dataclass
class Dims:
    """Example sizes the model was run with, and the symbols they stand for in the graph."""

    batch: int
    sequence: int | None = None
    batch_example: int = 8
    sequence_example: int | None = None


@dataclass
class BuiltGraph:
    package: dict[str, Any]
    bindings: dict[str, list[Any]]  # graph state key -> [original key, shape, options] (weights.binding_options)
    visual_nodes: int = 0
    opaque_nodes: int = 0
    opaque_classes: Counter[str] = field(default_factory=Counter)
    hidden_edges: int = 0  # connections an external node cannot show (more than MAX_INPUTS, or a second output)
    head: dict[str, Any] | None = None  # the node feeding the first output, when it is a Linear
    library_nodes: int = 0  # library-backed nodes (D2): rebuilt from their library class, trainable
    retry_parents: set[str] = field(default_factory=set)  # module paths whose call cannot be replayed alone
    retry_modules: set[str] = field(default_factory=set)  # modules whose forward mixes outside tensors into the graph


def _identifier(text: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_") or "node"
    if base[0].isdigit():
        base = f"n_{base}"
    base = base[:MAX_ID]
    if keyword.iskeyword(base) or base in RESERVED_IDS:
        base = f"{base[: MAX_ID - 5]}_node"
    candidate, i = base, 2
    while candidate in taken:
        suffix = f"_{i}"
        candidate, i = f"{base[: MAX_ID - len(suffix)]}{suffix}", i + 1
    taken.add(candidate)
    return candidate


def _marked(shape: torch.Size, dims: Dims) -> list[int]:
    out = []
    for axis, size in enumerate(shape):
        if axis == 0 and size == dims.batch:
            out.append(BATCH_MARK)
        elif dims.sequence is not None and size == dims.sequence:
            out.append(SEQUENCE_MARK)
        else:
            out.append(int(size))
    return out


def _symbolic(shape: torch.Size, dims: Dims) -> list[int | str]:
    marks: dict[int, str] = {BATCH_MARK: "B", SEQUENCE_MARK: "T"}
    return [marks.get(v, v) for v in _marked(shape, dims)]


def _dtype(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _label(text: str) -> str:
    return text if len(text) <= MAX_LABEL else text[: MAX_LABEL - 1] + "…"


class _Builder:
    def __init__(self, trace: Trace, dims: Dims) -> None:
        self.trace = trace
        self.dims = dims
        self.taken: set[str] = set(trace.inputs)
        self.nodes: list[dict[str, Any]] = []
        self.weights: dict[str, str] = {}  # component node -> the original key of its shareable ``weight``
        self.class_tokens: dict[int, str] = {}  # call index of an add -> class token parameter it completes
        self.ports: dict[int, list[str | None]] = {}  # call index -> endpoint per output
        self.edges: list[tuple[str, str, int]] = []  # src, dst, consumer call index
        self.aliases: dict[int, Source] = {}  # identity calls: their output is their input
        self.library_calls: dict[int, str] = {}  # call index -> module path, for library nodes
        self.result = BuiltGraph(package={}, bindings={})
        self.reason = ""  # why the last module call could not be a library node

    def endpoint(self, source: Source) -> str | None:
        while source.call in self.aliases:
            source = self.aliases[source.call]
        if source.call == GRAPH_INPUT:
            return f"$in:{source.name}"
        if source.index and source.call in self.library_calls:  # a library node shows only its first output
            self.result.retry_parents.add(self.library_calls[source.call])
        ports = self.ports.get(source.call, [])
        return ports[source.index] if source.index < len(ports) else None

    def mapped(self, call: Call) -> tuple[str, dict[str, Any]] | None:
        if call.kind == "module":
            assert call.module is not None
            found = module_op(call.module)
        else:
            if call.target in PASSTHROUGH and len(call.inputs) == 1:
                return IDENTITY, {}
            shape = call.outputs[0].shape
            found = function_op(call.target, call.args, call.kwargs, len(call.inputs), call.tensor_args, shape)
        if found is None or found[0] == IDENTITY:
            return found
        component = get_component(found[0])
        if component is None or len(component.inputs) != len(call.inputs) or call.tensor_args != len(call.inputs):
            return None
        return found

    def add(self, index: int, call: Call) -> None:
        self.reason = ""
        steps = self._steps(index, call)
        if steps is not None:
            if steps:
                self._expand(index, call, steps)
            return
        mapped = self.mapped(call)
        if mapped is not None and mapped[0] == IDENTITY:
            if len(call.inputs) == 1:
                self.aliases[index] = call.inputs[0]
                return
            mapped = None
        node_id = _identifier(call.target if call.kind == "module" else f"{call.target.strip('_')}", self.taken)
        if mapped is not None:
            op, params = mapped
            component = get_component(op)
            assert component is not None
            ports = [p.name for p in component.inputs]
            self.ports[index] = [f"{node_id}:{port}" for port in component.outputs[: len(call.outputs)]]
            label = type(call.module).__name__ if call.module is not None else component.label
            node: dict[str, Any] = {"id": node_id, "uid": node_id, "op": op, "params": params, "label": _label(label)}
            if call.module is not None:
                self._bind(node_id, call.target, call.module)
            self.result.visual_nodes += 1
        else:
            library = self._library(node_id, call) if call.kind == "module" else None
            if library is not None:
                ports, node = library
                self.library_calls[index] = call.target
            else:
                if call.kind == "function" and call.tensor_args > len(call.inputs) and call.context:
                    self.result.retry_modules.add(call.context)  # e.g. a position table added inside a block
                ports, node = self._external(node_id, call)
            self.ports[index] = [f"{node_id}:out"] + [None] * (len(call.outputs) - 1)
        self.nodes.append(node)
        for port, source in zip(ports, call.inputs, strict=False):
            src = self.endpoint(source)
            if src is None:
                self.result.hidden_edges += 1
                continue
            self.edges.append((src, f"{node_id}:{port}", index))

    def _steps(self, index: int, call: Call) -> list[Step] | None:
        """The component steps of a call of a model-family module or of a learned position table; an empty list for a
        call whose work a later call completes (a class token joined before its positions are added)."""
        if len(call.inputs) != 1:
            return None
        if call.module is not None:
            return expand(call.module, call.args, call.kwargs)
        constant = call.constants[0] if len(call.constants) == 1 else None
        if constant is None:
            return None
        if call.target in ("add", "__add__", "__radd__", "__iadd__"):
            width = constant.shape[-1]
            if index in self.class_tokens:
                weights = {"cls": Weight((self.class_tokens[index],)), "positions": Weight((constant.path,))}
                params = {"dim": width, "tokens": constant.shape[PATCH_DIM]}
                return [Step("positions", "pack.vision.ClassTokenPosition@1", params, weights=weights)]
            if constant.kind == "positions":
                weights = {"weight.weight": Weight((f"{constant.path}.weight",))}
                params = {"max_len": constant.shape[0], "dim": width}
                return [Step("positions", "core.nn.PositionalEmbedding@1", params, weights=weights)]
        if call.target in ("cat", "concat"):
            consumer = self._class_token(index, call)
            if consumer is not None:
                self.class_tokens[consumer] = constant.path
                self.aliases[index] = call.inputs[0]
                return []
        return None

    def _class_token(self, index: int, call: Call) -> int | None:
        """The add that gives ``cat([class token, patches], 1)`` its positions, when nothing else uses the cat."""
        parts = list(call.args[0]) if call.args else []
        token = call.constants[0]
        dim = call.args[1] if len(call.args) > 1 else call.kwargs.get("dim", 0)
        if len(parts) != PAIR or id(parts[-1]) not in call.graph_ids or dim != PATCH_DIM:
            return None
        width = call.outputs[0].shape[-1]
        if token is None or token.kind != "parameter" or tuple(token.shape) != (1, 1, width):
            return None
        users = [i for i, c in enumerate(self.trace.calls) if any(s.call == index for s in c.inputs)]
        if len(users) != 1 or any(s.call == index for s in self.trace.outputs.values()):
            return None
        user = self.trace.calls[users[0]]
        added = user.constants[0] if len(user.constants) == 1 else None
        positions = (1, *call.outputs[0].shape[1:])
        whole = user.target in ("add", "__add__", "__radd__", "__iadd__") and len(user.inputs) == 1
        return users[0] if whole and added and added.kind == "parameter" and added.shape == positions else None

    def _expand(self, index: int, call: Call, steps: list[Step]) -> None:
        """One component node per step, wired as the steps say; their weights bind to the module's."""
        state = call.module.state_dict(keep_vars=True) if call.module is not None else {}
        prefix = f"{call.target}." if call.module is not None else ""
        ends: dict[str, str] = {}
        for step in steps:
            name = f"{prefix}{step.name}" if len(steps) > 1 or not prefix else call.target
            node_id = _identifier(name, self.taken)
            component = get_component(step.op)
            assert component is not None
            label = type(call.module).__name__ if call.module is not None and len(steps) == 1 else component.label
            self.nodes.append(
                {"id": node_id, "uid": node_id, "op": step.op, "params": step.params, "label": _label(label)}
            )
            for port, wanted in zip(component.inputs, step.inputs, strict=True):
                src = self.endpoint(call.inputs[0]) if wanted == INPUT else ends[wanted]
                if src is None:
                    self.result.hidden_edges += 1
                    continue
                self.edges.append((src, f"{node_id}:{port.name}", index))
            for key, weight in step.weights.items():
                shape = state[weight.sources[0]].shape if state else self._shape(call, weight.sources[0])
                self._bind_weight(node_id, key, [f"{prefix}{s}" for s in weight.sources], shape, weight.transpose)
            ends[step.name] = f"{node_id}:{component.outputs[0]}"
        self.ports[index] = [ends[steps[-1].name]] + [None] * (len(call.outputs) - 1)

    def _shape(self, call: Call, name: str) -> torch.Size:
        """The shape of an original parameter used outside any unit."""
        known = {c.path: c.shape for other in self.trace.calls for c in other.constants if c is not None}
        return known.get(name) or known[name.removesuffix(".weight")]

    def _bind_weight(self, node_id: str, key: str, names: list[str], shape: torch.Size, transpose: bool) -> None:
        options: dict[str, Any] = {}
        if len(names) > 1:
            options["join"] = names[1:]
        if transpose:
            options["transpose"] = True
        if len(names) == 1 and names[0] in self.trace.tied:
            options["also"] = self.trace.tied[names[0]]
        if key == "weight" and not options.keys() - {"also"}:
            self.weights[node_id] = names[0]
        self.result.bindings[f"{node_id}.{key}"] = [names[0], list(shape), *([options] if options else [])]

    def ties(self, nodes: list[dict[str, Any]]) -> None:
        """Mark component nodes that hold the same weight (a language-model head reusing the embedding table) as
        sharing it; the weight then binds once, on the first of them."""
        first: dict[str, str] = {}
        for node in nodes:
            name = self.weights.get(node["id"])
            component = get_component(node["op"])
            if name not in self.trace.tied or component is None or component.weight_shape is None:
                continue
            source = first.setdefault(min([name, *self.trace.tied[name]]), node["id"])
            if source != node["id"]:
                node["shares"] = source
                del self.result.bindings[f"{node['id']}.weight"]

    def _library(self, node_id: str, call: Call) -> tuple[list[str], dict[str, Any]] | None:
        """A library-backed node for an unmapped module call, or None (the reason goes on the external node)."""
        assert call.module is not None
        self.reason = ""
        if not 1 <= len(call.inputs) <= MAX_INPUTS:
            self.reason = f"it takes {len(call.inputs)} graph inputs (a node shows 1 to {MAX_INPUTS})"
            return None
        init, why = constructor(call.module)
        if init is None:
            self.reason = why
            return None
        template, why = call_template(call.args, call.kwargs, {t: i for i, t in enumerate(call.graph_ids)})
        if template is None:
            self.reason = why
            self.result.retry_parents.add(call.target)
            return None
        first = call.outputs[0]
        count = len(call.inputs)
        node = {
            "id": node_id,
            "uid": node_id,
            "op": library_component_id(count),
            "params": {
                "class_path": class_path(call.module),
                "init": init,
                "call": template,
                "parameters": sum(p.numel() for p in call.module.parameters()),
                "out_shape": _marked(first.shape, self.dims),
                "out_dtype": _dtype(first),
            },
            "label": _label(f"Library: {type(call.module).__name__}"),
        }
        self._bind(node_id, call.target, call.module)
        self.result.library_nodes += 1
        return input_ports(count), node

    def _external(self, node_id: str, call: Call) -> tuple[list[str], dict[str, Any]]:
        count = min(len(call.inputs), MAX_INPUTS)
        self.result.hidden_edges += len(call.inputs) - count
        name = type(call.module).__name__ if call.module is not None else call.target
        weights = call.absorbed + (sum(p.numel() for p in call.module.parameters()) if call.module is not None else 0)
        first = call.outputs[0]
        node = {
            "id": node_id,
            "uid": node_id,
            "op": component_id(count),
            "params": {"parameters": weights, "out_shape": _marked(first.shape, self.dims), "out_dtype": _dtype(first)},
            "label": _label(f"External: {name}"),
            EXTRA_KEY: {
                "kind": "import",
                "class": f"{type(call.module).__module__}.{name}" if call.module is not None else name,
                "path": call.target if call.module is not None else None,
                "reason": self.reason or "no component or library class reproduces it",
            },
        }
        self.result.opaque_nodes += 1
        self.result.opaque_classes[name] += 1
        return input_ports(count)[: len(call.inputs)], node

    def _bind(self, node_id: str, path: str, module: nn.Module) -> None:
        for key, tensor in module.state_dict(keep_vars=True).items():
            self._bind_weight(node_id, key, [f"{path}.{key}" if path else key], tensor.shape, transpose=False)

    def outputs(self) -> list[tuple[str, str]]:
        found = []
        for name, source in self.trace.outputs.items():
            src = self.endpoint(source)
            if src is not None:
                found.append((_identifier(name, set()), src))
        return found

    def reachable(self, outputs: list[tuple[str, str]]) -> set[str]:
        """Node ids from which a graph output can be reached."""
        feeds: dict[str, list[str]] = {}
        for src, dst, _ in self.edges:
            feeds.setdefault(dst.split(":", 1)[0], []).append(src.split(":", 1)[0])
        seen: set[str] = set()
        frontier = [src.split(":", 1)[0] for _, src in outputs]
        while frontier:
            node = frontier.pop()
            if node in seen or node == "$in":
                continue
            seen.add(node)
            frontier.extend(feeds.get(node, []))
        return seen


def build(trace: Trace, dims: Dims, name: str) -> BuiltGraph:
    """The MGIR package of a trace; raises ValueError when no graph output can be reached from the inputs."""
    builder = _Builder(trace, dims)
    for index, call in enumerate(trace.calls):
        builder.add(index, call)
    outputs = builder.outputs()
    if not outputs:
        raise ValueError("None of the model's outputs depends on its inputs as recorded; it cannot be shown as a graph")
    keep = builder.reachable(outputs)
    nodes = [node for node in builder.nodes if node["id"] in keep]
    result = builder.result
    result.library_nodes = sum(1 for n in nodes if n["op"].startswith("core.library."))
    result.visual_nodes = sum(1 for n in nodes if EXTRA_KEY not in n) - result.library_nodes
    result.opaque_nodes = len(nodes) - result.visual_nodes - result.library_nodes
    result.opaque_classes = Counter(n["label"].removeprefix("External: ") for n in nodes if EXTRA_KEY in n)
    builder.ties(nodes)
    result.bindings = {k: v for k, v in result.bindings.items() if k.split(".", 1)[0] in keep}
    edges = [{"src": s, "dst": d} for s, d, _ in builder.edges if d.split(":", 1)[0] in keep]
    edges += [{"src": src, "dst": f"$out:{out}"} for out, src in outputs]
    head_src = outputs[0][1].split(":", 1)[0]
    head = next((n for n in nodes if n["id"] == head_src and n["op"] == "core.nn.Linear@1"), None)
    result.head = head
    symbols: dict[str, Any] = {"B": {"kind": "batch", "min": 1, "example": dims.batch_example}}
    if dims.sequence is not None:
        symbols["T"] = {"kind": "seq", "min": 1, "example": dims.sequence_example or dims.sequence}
    layout: dict[str, list[int]] = {f"$in:{n}": [0, 0] for n in trace.inputs}
    for i, node in enumerate(nodes, start=1):
        layout[node["id"]] = [0, i * GAP]
    for out, _ in outputs:
        layout[f"$out:{out}"] = [0, (len(nodes) + 1) * GAP]
    result.package = {
        "kind": "model_package",
        "name": name,
        "symbols": symbols,
        "definitions": {
            "Model": {
                "doc": f"Imported from {name}.",
                "inputs": [
                    {"name": n, "type": {"dtype": _dtype(t), "shape": _symbolic(t.shape, dims)}}
                    for n, t in trace.inputs.items()
                ],
                "outputs": [{"name": out} for out, _ in outputs],
                "nodes": nodes,
                "edges": edges,
            }
        },
        "submodels": {"model": {"definition": "Model"}},
        "layout": {"Model": layout},
    }
    return result
