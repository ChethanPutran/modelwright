"""Graph validation (module C, d09 §11): structure, parameters, shapes and dtypes, and a resource estimate.

``analyze`` runs the passes in order and keeps going after errors, so one bad node does not hide problems elsewhere;
nodes downstream of a node that could not be analysed get unknown types and are skipped. The result feeds both the
editor (diagnostics, edge shapes) and code generation (resolved parameters, statement order).
"""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from backend.core.engines.model_studio.components import (
    REQUIRED,
    Component,
    Param,
    ParamError,
    PortSpec,
    get_component,
    normalize_params,
)
from backend.core.engines.model_studio.config import MODEL_STUDIO, ModelStudioConfig
from backend.core.engines.model_studio.expressions import ExpressionError, evaluate, is_expression
from backend.core.engines.model_studio.mgir import Definition, ModelPackage, Node, content_hash
from backend.core.engines.model_studio.shapes import DTYPES, FLOATING, ShapeEnv, ShapeError, TensorType, describe
from backend.core.engines.model_studio.trainability import node_backing
from backend.core.platform.first_party import install_hint, provider

GRAPH_IN = "$in"
GRAPH_OUT = "$out"
SUBGRAPH_CATEGORY = "subgraph"  # category of the component made for a node that instantiates a definition
MAX_SUBGRAPH_DEPTH = 8
_DEF_PARAM_KINDS = {"int": "int", "float": "float", "bool": "bool"}
_PAIR = 2  # "needs both a and b"


@dataclass
class Diagnostic:
    code: str
    message: str
    severity: str = "error"
    node: str | None = None
    port: str | None = None
    param: str | None = None
    edge: int | None = None
    fixes: list[dict[str, Any]] = field(default_factory=list)
    # For the problems list: a headline without the node prefix, why it is a problem, and for a shape mismatch the
    # input shape the node got and the one it needs (drawn on the edge).
    title: str | None = None
    detail: str | None = None
    actual: str | None = None
    expected: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None and v != []}


@dataclass
class Endpoint:
    node: str  # node id, or "$in" / "$out"
    port: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.node, self.port)


@dataclass
class _InferOutcome:
    """What a component's shape rule did for one set of input types: the output types or the error, plus the
    assumptions it recorded. A pure function of the component, its parameters and the input types."""

    component: Component
    outputs: dict[str, TensorType] | None
    error: ShapeError | None
    assumptions: list[tuple[str, str, str]]


@dataclass
class _ParamOutcome:
    """Result of resolving one node's parameters: the values and count, or the diagnostics it produced."""

    component: Component
    params: dict[str, Any] | None
    count: int
    diagnostics: list[tuple[str, str, dict[str, Any]]]


class NodeCache:
    """Per-node memo that makes validation incremental (module C, d09 §11).

    A node's shape result depends only on its component, resolved parameters and input types, so a re-validation after
    an edit re-runs the rule only for nodes whose inputs changed (the edited node and whatever downstream of it saw a
    different type) and replays the rest. Results are identical to a full validation because the key is the full
    input of the pure rule; the cache never trusts a caller's hint. ``evaluated`` and ``reused`` list the nodes of
    the last ``analyze`` call. Thread-safe; bounded (oldest entries leave first).
    """

    def __init__(self, max_entries: int = 4096) -> None:
        self.max_entries = max_entries
        self._infer: OrderedDict[Any, _InferOutcome] = OrderedDict()
        self._params: OrderedDict[Any, _ParamOutcome] = OrderedDict()
        self._env_key: Any = None
        self._lock = threading.Lock()
        self.evaluated: list[str] = []
        self.reused: list[str] = []

    def begin(self, env_key: Any) -> None:
        """Start one analysis; symbol examples and the default batch are part of every key, so a change clears."""
        with self._lock:
            if env_key != self._env_key:
                self._infer.clear()
                self._params.clear()
                self._env_key = env_key
            self.evaluated = []
            self.reused = []

    def get_infer(self, key: Any, component: Component) -> _InferOutcome | None:
        with self._lock:
            hit = self._infer.get(key)
            if hit is None or hit.component is not component:
                return None
            self._infer.move_to_end(key)
            return hit

    def put_infer(self, key: Any, outcome: _InferOutcome) -> None:
        with self._lock:
            self._infer[key] = outcome
            while len(self._infer) > self.max_entries:
                self._infer.popitem(last=False)

    def get_params(self, key: Any, component: Component) -> _ParamOutcome | None:
        with self._lock:
            hit = self._params.get(key)
            if hit is None or hit.component is not component:
                return None
            self._params.move_to_end(key)
            return hit

    def put_params(self, key: Any, outcome: _ParamOutcome) -> None:
        with self._lock:
            self._params[key] = outcome
            while len(self._params) > self.max_entries:
                self._params.popitem(last=False)


def downstream_nodes(package: ModelPackage, changed: list[str], definition: str | None = None) -> list[str]:
    """The changed nodes and every node reachable from them in ``definition`` (default: the main one)."""
    try:
        _, main = package.main_definition()
    except ValueError:
        return []
    target = package.definitions.get(definition) if definition else main
    if target is None:
        return []
    children: dict[str, list[str]] = defaultdict(list)
    for edge in target.edges:
        src, dst = _parse_endpoint(edge.src), _parse_endpoint(edge.dst)
        if src and dst:
            children[src.node].append(dst.node)
    known = {n.id for n in target.nodes}
    seen: set[str] = set()
    frontier = [n for n in changed if n in known]
    while frontier:
        n = frontier.pop()
        if n not in seen:
            seen.add(n)
            frontier.extend(children[n])
    return [n.id for n in target.nodes if n.id in seen]


def _stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


@dataclass
class Analysis:
    package: ModelPackage
    definition_name: str = ""
    definition: Definition | None = None
    env: ShapeEnv = field(default_factory=ShapeEnv)
    order: list[Node] = field(default_factory=list)
    components: dict[str, Component] = field(default_factory=dict)
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    inputs_of: dict[str, dict[str, Endpoint]] = field(default_factory=dict)  # node -> port -> source
    output_sources: dict[str, Endpoint] = field(default_factory=dict)  # graph output -> source
    used_outputs: set[tuple[str, str]] = field(default_factory=set)
    types: dict[tuple[str, str], TensorType] = field(default_factory=dict)
    edges: list[tuple[Endpoint, Endpoint] | None] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    param_counts: dict[str, int] = field(default_factory=dict)
    config: ModelStudioConfig = field(default_factory=lambda: MODEL_STUDIO)
    stack: tuple[str, ...] = ()  # enclosing definitions while analysing a subgraph instance
    subgraphs: dict[str, Analysis] = field(default_factory=dict)  # instance node id -> analysis of its body
    definition_of: dict[str, str] = field(default_factory=dict)  # instance node id -> definition name
    ties: dict[str, str] = field(default_factory=dict)  # node id -> node whose weight it shares
    cache: NodeCache | None = None  # set on the top-level analysis only; subgraph bodies are never cached

    @property
    def nested(self) -> bool:
        return bool(self.stack)

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]

    def add(self, code: str, message: str, **where: Any) -> None:
        severity = "warning" if code.startswith("W-") else ("info" if code.startswith("I-") else "error")
        self.diagnostics.append(Diagnostic(code, message, severity=severity, **where))


def analyze(
    package: ModelPackage,
    config: ModelStudioConfig = MODEL_STUDIO,
    definition: str | None = None,
    cache: NodeCache | None = None,
) -> Analysis:
    """Analyse the main definition, or ``definition`` on its own (declared input types, parameter defaults).

    With a ``cache`` kept from an earlier call, only nodes whose parameters or input types changed are re-checked; the
    result equals a full analysis."""
    a = Analysis(package=package, config=config, cache=cache)
    try:
        main_name, main = package.main_definition()
    except ValueError as exc:
        a.add("E-STRUCT-000", str(exc))
        return a
    if definition is None or definition == main_name:
        a.definition_name, a.definition = main_name, main
        sub = package.submodels.get("model") or next(iter(package.submodels.values()))
        args: dict[str, Any] = dict(sub.args)
    elif definition in package.definitions:
        a.definition_name, a.definition = definition, package.definitions[definition]
        args = {}
    else:
        a.add("E-STRUCT-000", f"The package has no definition '{definition}'")
        return a
    total_nodes = sum(len(d.nodes) for d in package.definitions.values())
    total_edges = sum(len(d.edges) for d in package.definitions.values())
    if total_nodes > config.max_nodes or total_edges > config.max_edges:
        a.add("E-LIMIT-001", f"Graphs are limited to {config.max_nodes} nodes and {config.max_edges} edges")
        return a
    a.env = ShapeEnv.from_symbols(package.symbols, config.default_batch_example)
    if cache is not None:
        cache.begin(
            (
                definition,
                sorted((str(s), v) for s, v in a.env.examples.items()),
                sorted(a.env.symbols),
                sorted((str(s), v) for s, v in a.env.maxima.items()),
            )
        )
    bindings = _bind_definition_params(a, a.definition, args)
    _run(a, a.definition, bindings)
    from backend.core.engines.model_studio import estimators  # lazy: estimators imports this module

    estimators.check(a)
    _summarise(a)
    return a


def _run(a: Analysis, definition: Definition, bindings: dict[str, Any], input_types: dict[str, TensorType] | None = None) -> None:
    _check_structure(a, definition)
    _resolve_params(a, definition, bindings)
    _check_shares(a, definition)
    for node in definition.nodes:
        backing, reason = node_backing(node)
        if backing == "not_trainable":
            a.add("W-TRAIN-101", f"{node.label or node.id}: {reason}", node=node.id)
    _infer(a, definition, input_types)


# ------------------------------------------------------------------------------------------------------------------
# P1 structure
# ------------------------------------------------------------------------------------------------------------------


def _bind_definition_params(a: Analysis, definition: Definition, args: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for decl in definition.params:
        name = decl.get("name")
        if not isinstance(name, str):
            a.add("E-PARAM-001", "A definition parameter has no name")
            continue
        if name in args:
            values[name] = args[name]
        elif "default" in decl:
            values[name] = decl["default"]
        else:
            a.add("E-PARAM-001", f"Definition parameter '{name}' has no value and no default", param=name)
    return values


def _parse_endpoint(text: str) -> Endpoint | None:
    if ":" not in text:
        return None
    node, port = text.split(":", 1)
    return Endpoint(node, port) if node and port else None


def _check_structure(a: Analysis, definition: Definition) -> None:
    nodes: dict[str, Node] = {}
    input_names = {p.name for p in definition.inputs}
    output_names = {p.name for p in definition.outputs}
    for p in definition.inputs:
        if p.type is None:
            if not a.nested:
                a.add("E-STRUCT-009", f"Graph input '{p.name}' needs a declared dtype and shape", port=p.name)
        elif p.type.dtype not in DTYPES:
            a.add("E-DTYPE-002", f"Graph input '{p.name}' has unknown dtype '{p.type.dtype}'", port=p.name)
    for node in definition.nodes:
        if node.id in nodes:
            a.add("E-STRUCT-006", f"Two nodes are named '{node.id}'; node ids must be unique", node=node.id)
            continue
        if node.id in input_names or node.id in output_names:
            a.add("E-STRUCT-006", f"Node '{node.id}' has the same name as a graph input or output", node=node.id)
        nodes[node.id] = node
        component = get_component(node.op)
        if component is None and node.op in a.package.definitions:
            component = _subgraph_component(a, node)
            if component is None:
                continue
        if component is None:
            plugin = provider("component", node.op.split("@", 1)[0])
            hint = f": {install_hint(plugin)}" if plugin else ""
            a.add("E-STRUCT-007", f"Unknown component '{node.op}'{hint}", node=node.id)
            continue
        a.components[node.id] = component
        if node.enabled_if:
            a.add("E-STRUCT-008", "enabled_if is not supported yet", node=node.id)

    def port_exists(ep: Endpoint, as_source: bool) -> bool:
        if ep.node == GRAPH_IN:
            return as_source and ep.port in input_names
        if ep.node == GRAPH_OUT:
            return not as_source and ep.port in output_names
        comp = a.components.get(ep.node)
        if comp is None:
            return ep.node in nodes  # unknown component: already reported
        names = comp.outputs if as_source else [p.name for p in comp.inputs]
        return ep.port in names

    fan_in: dict[tuple[str, str], int] = defaultdict(int)
    for index, edge in enumerate(definition.edges):
        src, dst = _parse_endpoint(edge.src), _parse_endpoint(edge.dst)
        if src is None or dst is None:
            a.add("E-STRUCT-002", f"Edge {edge.src} → {edge.dst} is not in 'node:port' form", edge=index)
            a.edges.append(None)
            continue
        bad = [ep for ep, as_src in ((src, True), (dst, False)) if not port_exists(ep, as_src)]
        if bad:
            ep = bad[0]
            what = "node" if ep.node not in nodes and ep.node not in (GRAPH_IN, GRAPH_OUT) else "port"
            a.add(
                "E-STRUCT-002",
                f"Edge {edge.src} → {edge.dst} refers to a missing {what} '{ep.node}:{ep.port}'",
                edge=index,
                node=ep.node if ep.node in nodes else None,
            )
            a.edges.append(None)
            continue
        fan_in[dst.key] += 1
        if fan_in[dst.key] > 1:
            a.add(
                "E-STRUCT-005",
                f"Input {dst.node}:{dst.port} has more than one incoming edge",
                edge=index,
                node=dst.node if dst.node != GRAPH_OUT else None,
                port=dst.port,
            )
            a.edges.append(None)
            continue
        a.edges.append((src, dst))
        a.used_outputs.add(src.key)
        if dst.node == GRAPH_OUT:
            a.output_sources[dst.port] = src
        else:
            a.inputs_of.setdefault(dst.node, {})[dst.port] = src

    for node_id, comp in a.components.items():
        connected = a.inputs_of.get(node_id, {})
        for port in comp.inputs:
            if port.name not in connected and not port.optional:
                names = [p.name for p in comp.inputs if not p.optional]
                needs = names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" and {names[-1]}"
                a.add(
                    "E-STRUCT-004",
                    f"Input '{port.name}' of {node_id} ({comp.label}) is not connected",
                    node=node_id,
                    port=port.name,
                    title=f"Missing input on {comp.label} port {port.name}",
                    detail=f"{comp.label} needs {'both ' if len(names) == _PAIR else ''}{needs}.",
                )
    for name in output_names - set(a.output_sources):
        a.add("E-STRUCT-003", f"Graph output '{name}' is not connected to anything", port=name)
    if not definition.outputs:
        a.add("E-STRUCT-003", "The graph has no outputs; add one and connect the last node to it")

    a.order = _topological_order(a, definition, nodes)
    _dead_nodes(a, definition)


def _topological_order(a: Analysis, definition: Definition, nodes: dict[str, Node]) -> list[Node]:
    indegree = {n: 0 for n in nodes}
    children: dict[str, list[str]] = defaultdict(list)
    for pair in a.edges:
        if pair and pair[0].node in nodes and pair[1].node in nodes:
            indegree[pair[1].node] += 1
            children[pair[0].node].append(pair[1].node)
    position = {n.id: i for i, n in enumerate(definition.nodes)}
    ready = deque(sorted((n for n, d in indegree.items() if d == 0), key=position.__getitem__))
    order: list[Node] = []
    while ready:
        current = ready.popleft()
        order.append(nodes[current])
        for child in sorted(children[current], key=position.__getitem__):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(order) < len(nodes):
        cyclic = sorted(n for n, d in indegree.items() if d > 0)
        a.add(
            "E-STRUCT-001",
            f"The graph has a cycle through {', '.join(cyclic)}; recurrence must use an RNN node",
            node=cyclic[0],
        )
    return order


def _dead_nodes(a: Analysis, definition: Definition) -> None:
    reaches_output = set()
    frontier = [src.node for src in a.output_sources.values()]
    while frontier:
        n = frontier.pop()
        if n in reaches_output or n == GRAPH_IN:
            continue
        reaches_output.add(n)
        frontier.extend(src.node for src in a.inputs_of.get(n, {}).values())
    dead = [n for n in definition.nodes if n.id in a.components and n.id not in reaches_output]
    # One dead end whose output feeds nothing: a missing input of a contributing node is offered to it, and the nodes
    # that only lead to it are not warned about separately (connecting it fixes both).
    dangling = [n for n in dead if not any((n.id, out) in a.used_outputs for out in a.components[n.id].outputs)]
    offered: set[str] = set()
    if len(dangling) == 1:
        end = dangling[0]
        name = _display_name(end)
        for d in a.diagnostics:
            if d.code == "E-STRUCT-004" and d.node in reaches_output and d.port:
                d.detail = f"{d.detail or ''} The {name} output is not connected to anything.".strip()
                op = {"type": "connect", "src": f"{end.id}:{a.components[end.id].outputs[0]}", "dst": f"{d.node}:{d.port}"}
                d.fixes.append({"label": f"Connect {name} output", "op": op})
                offered = _ancestors(a, end.id)
    for node in dead:
        if node.id not in offered:
            a.add("W-STRUCT-101", f"{node.id} does not contribute to any graph output", node=node.id)


def _ancestors(a: Analysis, node_id: str) -> set[str]:
    """The node and every node upstream of it in the edited definition."""
    seen: set[str] = set()
    frontier = [node_id]
    while frontier:
        n = frontier.pop()
        if n in seen or n == GRAPH_IN:
            continue
        seen.add(n)
        frontier.extend(src.node for src in a.inputs_of.get(n, {}).values())
    return seen


def _display_name(node: Node) -> str:
    """The node's display label, else its id."""
    return node.label or node.id


def _subgraph_component(a: Analysis, node: Node) -> Component | None:
    """A component for a node whose op names another definition of the package (d09 §4)."""
    name = node.op
    if name == a.definition_name or name in a.stack:
        a.add("E-STRUCT-010", f"{node.id} uses '{name}' inside itself; subgraphs cannot be recursive", node=node.id)
        return None
    if len(a.stack) >= MAX_SUBGRAPH_DEPTH:
        a.add("E-STRUCT-010", f"Subgraphs are nested more than {MAX_SUBGRAPH_DEPTH} deep at {node.id}", node=node.id)
        return None
    definition = a.package.definitions[name]
    params = [
        Param(
            decl["name"],
            _DEF_PARAM_KINDS.get(str(decl.get("type", "int")), "int"),
            default=decl.get("default", REQUIRED),
            description=str(decl.get("doc", "")),
        )
        for decl in definition.params
        if isinstance(decl.get("name"), str)
    ]

    def body() -> Analysis:
        return Analysis(
            package=a.package,
            definition_name=name,
            definition=definition,
            env=a.env,
            config=a.config,
            stack=(*a.stack, a.definition_name),
        )

    def count(p: dict[str, Any]) -> int:
        inner = body()
        _check_structure(inner, definition)
        _resolve_params(inner, definition, p)
        return sum(inner.param_counts.values())

    def rule(env: ShapeEnv, p: dict[str, Any], inputs: dict[str, TensorType]) -> dict[str, TensorType]:
        inner = body()
        _run(inner, definition, p, inputs)
        a.subgraphs[node.id] = inner
        if inner.errors:
            first = inner.errors[0]
            raise ShapeError("E-SUBGRAPH-001", f"inside {name}: {first.message}")
        missing = [o.name for o in definition.outputs if o.name not in inner.output_sources]
        if missing:
            raise ShapeError("E-SUBGRAPH-001", f"inside {name}: output '{missing[0]}' is not connected")
        return {o.name: inner.types[inner.output_sources[o.name].key] for o in definition.outputs}

    a.definition_of[node.id] = name
    return Component(
        id=f"{SUBGRAPH_CATEGORY}.{name}",
        version=1,
        category=SUBGRAPH_CATEGORY,
        label=name,
        summary=definition.doc,
        inputs=[PortSpec(p.name, "any") for p in definition.inputs],
        outputs=[p.name for p in definition.outputs],
        params=params,
        rule=rule,
        count=count,
    )


# ------------------------------------------------------------------------------------------------------------------
# P2 parameters
# ------------------------------------------------------------------------------------------------------------------


def _resolve_params(a: Analysis, definition: Definition, bindings: dict[str, Any]) -> None:
    for node in definition.nodes:
        comp = a.components.get(node.id)
        if comp is None:
            continue
        raw: dict[str, Any] = {}
        failed = False
        for name, value in node.params.items():
            if is_expression(value):
                try:
                    raw[name] = evaluate(str(value), bindings)
                except ExpressionError as exc:
                    a.add("E-PARAM-001", f"{node.id}.{name}: {exc}", node=node.id, param=name)
                    failed = True
            else:
                raw[name] = value
        if failed:
            continue
        cache = a.cache if node.id not in a.definition_of else None
        key = (node.id, comp.ref, _stable(raw)) if cache is not None else None  # messages name the node
        outcome = cache.get_params(key, comp) if cache is not None else None
        if outcome is None:
            outcome = _check_params(node.id, comp, raw)
            if cache is not None:
                cache.put_params(key, outcome)
        for code, message, where in outcome.diagnostics:
            a.add(code, message, node=node.id, **where)
        if outcome.params is not None:
            a.params[node.id] = outcome.params
            a.param_counts[node.id] = outcome.count


def _check_params(node_id: str, comp: Component, raw: dict[str, Any]) -> _ParamOutcome:
    try:
        params = normalize_params(comp, raw)
    except ParamError as exc:
        return _ParamOutcome(
            comp, None, 0, [("E-PARAM-001", f"{node_id} ({comp.label}): {exc}", {"param": exc.param})]
        )
    failed = [
        ("E-PARAM-002", f"{node_id} ({comp.label}): {message}", {"param": param})
        for check, message, param in comp.checks
        if not check(params)
    ]
    if failed:
        return _ParamOutcome(comp, None, 0, failed)
    return _ParamOutcome(comp, params, comp.count(params), [])


def _check_shares(a: Analysis, definition: Definition) -> None:
    """``shares: <node>`` ties the node's ``weight`` to that node's (an output head reusing the embedding table).

    Both components must declare a weight shape and the shapes must be equal; the shared tensor is counted once, on the
    node it comes from. Ties do not chain, so the source may not share a weight itself."""
    nodes = {n.id: n for n in definition.nodes}
    for node in definition.nodes:
        if not node.shares or node.id not in a.params:
            continue
        source = nodes.get(node.shares)
        comp, src_comp = a.components[node.id], a.components.get(node.shares)
        problem = None
        if source is None or src_comp is None:
            problem = f"shares names '{node.shares}', which is not a node of this graph"
        elif source.id == node.id:
            problem = "a node cannot share its own weight"
        elif source.shares:
            problem = f"{source.id} shares a weight itself; share {source.shares} directly"
        elif comp.weight_shape is None or src_comp.weight_shape is None:
            which = comp if comp.weight_shape is None else src_comp
            problem = f"{which.label} has no weight that can be shared"
        elif source.id in a.params:
            mine, theirs = comp.weight_shape(a.params[node.id]), src_comp.weight_shape(a.params[source.id])
            if mine != theirs:
                problem = (
                    f"its weight is {list(mine)} but {source.id}'s is {list(theirs)}; tied weights need the same shape"
                )
        if problem:
            a.add("E-STRUCT-011", f"{node.id}: {problem}", node=node.id, param="shares")
            continue
        assert comp.weight_shape is not None
        a.ties[node.id] = node.shares
        a.param_counts[node.id] -= math.prod(comp.weight_shape(a.params[node.id]))


# ------------------------------------------------------------------------------------------------------------------
# P3 types and shapes
# ------------------------------------------------------------------------------------------------------------------


def _infer(a: Analysis, definition: Definition, input_types: dict[str, TensorType] | None = None) -> None:
    for port in definition.inputs:
        if input_types is not None:
            _bind_instance_input(a, port.name, port.type, input_types.get(port.name))
            continue
        if port.type is None or port.type.dtype not in DTYPES:
            continue
        try:
            a.types[(GRAPH_IN, port.name)] = TensorType(port.type.dtype, tuple(a.env.dim(d) for d in port.type.shape))
        except ShapeError as exc:
            a.add(exc.code, f"Graph input '{port.name}': {exc.message}", port=port.name)
    for node in a.order:
        comp, params = a.components.get(node.id), a.params.get(node.id)
        if comp is None or params is None:
            continue
        sources = a.inputs_of.get(node.id, {})
        inputs: dict[str, TensorType] = {}
        for spec in comp.inputs:
            src = sources.get(spec.name)
            if src is None and spec.optional:
                continue  # an unconnected optional input: the rule sees it missing
            if src is None or src.key not in a.types:
                break
            inputs[spec.name] = a.types[src.key]
        else:
            outcome = _evaluate_node(a, node, comp, params, inputs)
            a.env.assumptions.extend(outcome.assumptions)
            if outcome.error is not None:
                error = outcome.error
                fixes = [dict(f.to_dict(), op={**f.op, "node": node.id}) for f in error.fixes]
                src = sources.get(error.port) if error.port else None
                detail = None
                upstream_node = next((n for n in a.order if src is not None and n.id == src.node), None)
                if upstream_node is not None and error.actual:
                    upstream = _display_name(upstream_node)
                    detail = f"{upstream} outputs {error.actual}, so this layer cannot accept it."
                a.add(
                    error.code,
                    f"{node.id} ({comp.label}): {error.message}",
                    node=node.id,
                    port=error.port,
                    fixes=fixes,
                    title=error.title,
                    detail=detail,
                    actual=error.actual,
                    expected=error.expected,
                )
                continue
            outputs = outcome.outputs or {}
            for out_port, t in outputs.items():
                a.types[(node.id, out_port)] = t
            for lhs, rhs, where in outcome.assumptions:
                a.add(
                    "W-SHAPE-101",
                    f"{node.id}: assumed {lhs} == {rhs} ({where}); it cannot be checked statically",
                    node=node.id,
                )


def _evaluate_node(
    a: Analysis, node: Node, comp: Component, params: dict[str, Any], inputs: dict[str, TensorType]
) -> _InferOutcome:
    """Run the node's shape rule, or replay the cached result for the same component, parameters and input types.

    Subgraph instances are never cached: their rule records the body analysis on ``a``."""
    cache = a.cache if node.id not in a.definition_of else None
    key = (comp.ref, _stable(params), tuple(inputs.items())) if cache is not None else None
    if cache is not None:
        hit = cache.get_infer(key, comp)
        if hit is not None:
            cache.reused.append(node.id)
            return hit
    before = len(a.env.assumptions)
    try:
        outcome = _InferOutcome(comp, comp.rule(a.env, params, inputs), None, [])
    except ShapeError as exc:
        outcome = _InferOutcome(comp, None, exc, [])
    outcome.assumptions = list(a.env.assumptions[before:])
    del a.env.assumptions[before:]  # the caller appends them, so a replay and a fresh run add the same entries
    if cache is not None:
        cache.put_infer(key, outcome)
        cache.evaluated.append(node.id)
    return outcome


def _bind_instance_input(a: Analysis, name: str, declared: Any, actual: TensorType | None) -> None:
    """Inside a subgraph instance the incoming type is used; a declared type only fixes rank and dtype family."""
    if actual is None:
        return
    if declared is not None and declared.dtype in DTYPES:
        if declared.shape and len(declared.shape) != actual.rank:
            a.add(
                "E-SHAPE-002",
                f"Input '{name}' expects rank {len(declared.shape)} but receives {describe(a.env, actual)['label']}",
                port=name,
            )
            return
        if (declared.dtype in FLOATING) != (actual.dtype in FLOATING):
            a.add("E-DTYPE-001", f"Input '{name}' expects {declared.dtype} but receives {actual.dtype}", port=name)
            return
    a.types[(GRAPH_IN, name)] = actual


# ------------------------------------------------------------------------------------------------------------------
# P6 resource estimate and report
# ------------------------------------------------------------------------------------------------------------------


def _summarise(a: Analysis) -> None:
    if not a.param_counts and not a.components:
        a.add("I-GRAPH-001", "The graph is empty: drag components from the palette onto the canvas")


def report(a: Analysis, config: ModelStudioConfig = MODEL_STUDIO) -> dict[str, Any]:
    """JSON report for the editor."""
    env = a.env
    total_params = sum(a.param_counts.values())
    activation_elements = 0
    activations_known = True
    node_info: dict[str, Any] = {}
    backing = {n.id: node_backing(n) for n in a.definition.nodes} if a.definition else {}
    for node_id, comp in a.components.items():
        outputs = {}
        for port in comp.outputs:
            t = a.types.get((node_id, port))
            if t is None:
                continue
            outputs[port] = describe(env, t)
            n = env.numel(t)
            if n is None:
                activations_known = False
            else:
                activation_elements += n
        node_info[node_id] = {
            "component": comp.ref,
            "label": comp.label,
            "params": a.param_counts.get(node_id),
            "outputs": outputs,
            "resolved_params": _jsonable(a.params.get(node_id)),
        }
        node_info[node_id]["backing"], node_info[node_id]["backing_note"] = backing.get(node_id, ("component", ""))
        if node_id in a.definition_of:
            node_info[node_id]["definition"] = a.definition_of[node_id]
    edges = []
    for index, pair in enumerate(a.edges):
        if pair is None:
            continue
        src, dst = pair
        t = a.types.get(src.key)
        edges.append(
            {
                "index": index,
                "src": f"{src.node}:{src.port}",
                "dst": f"{dst.node}:{dst.port}",
                "type": describe(env, t) if t else None,
            }
        )
    graph_outputs = {
        name: describe(env, a.types[src.key]) for name, src in a.output_sources.items() if src.key in a.types
    }
    graph_inputs = {port: describe(env, t) for (node, port), t in a.types.items() if node == GRAPH_IN}
    weights = total_params * config.param_bytes
    act_bytes = activation_elements * 4 if activations_known else None
    batch = env.examples.get(env.symbols["B"]) if "B" in env.symbols else None
    return {
        "valid": not a.errors,
        "content_hash": content_hash(a.package),
        "definition": a.definition_name,
        "diagnostics": [d.to_dict() for d in a.diagnostics],
        "counts": {
            "errors": len(a.errors),
            "warnings": sum(1 for d in a.diagnostics if d.severity == "warning"),
        },
        "nodes": node_info,
        "edges": edges,
        "inputs": graph_inputs,
        "outputs": graph_outputs,
        "symbols": {str(s): v for s, v in env.examples.items()},
        "summary": {
            "parameters": total_params,
            "weights_bytes": weights,
            "activation_bytes": act_bytes,
            "training_bytes_estimate": (
                total_params * (config.param_bytes * 2 + config.adam_state_bytes) + 2 * act_bytes
                if act_bytes is not None
                else None
            ),
            "batch_example": batch,
            "note": "Estimate: fp32 weights, gradients and AdamW state, forward activations at the example "
            "symbol values, doubled for backward. The dry-run measures shapes exactly.",
        },
    }


def _jsonable(params: dict[str, Any] | None) -> dict[str, Any] | None:
    if params is None:
        return None
    return {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}
