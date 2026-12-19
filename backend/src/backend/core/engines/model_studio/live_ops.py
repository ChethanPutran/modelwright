"""Graph operations of the live co-editing room (d21 CoEditing, ISS-0121): what they are, how they apply, what changed.

An operation edits one field of the working copy, so two people editing different nodes or settings never collide:

- ``set_param``: one parameter of a node (``value`` null removes it);
- ``set_node``: add a node, or replace the node with the same id (``value`` is the MGIR node);
- ``remove_node``: a node, its edges and its layout entry;
- ``add_edge`` / ``remove_edge``: one edge (``src``, ``dst``);
- ``set_layout``: one layout entry (a node's position; ``node`` is the layout key, ``value`` null removes it);
- ``replace_package``: the whole package (``value``), for edits that change several definitions at once. Only accepted
  when it is based on the room's latest version.

Nodes are found by uid, else by id, in ``definition`` (the main definition when omitted). Conflicts resolve last writer
wins per (node, field): the batch the server sequences later overwrites the field.

``apply_ops(strict=True)`` is the check at the server that receives a batch: an operation that cannot apply (a node that
was removed meanwhile, an invalid node) rejects the whole batch. Every room then applies the sequenced batch with
``strict=False``, which skips such an operation the same way everywhere, so all copies stay equal.
"""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from backend.core.engines.model_studio.diff import node_label
from backend.core.engines.model_studio.mgir import ModelPackage, Node
from backend.core.engines.model_studio.validator import analyze

OpKind = Literal["set_param", "set_node", "remove_node", "add_edge", "remove_edge", "set_layout", "replace_package"]
# Structure errors an edit may not introduce: a cycle, an edge to a missing node or port, two edges into one input,
# duplicate ids, an unknown component, a recursive subgraph. Others (an unconnected input or output) are normal while
# someone is still drawing and only add diagnostics.
BREAKING_CODES = frozenset(
    {"E-STRUCT-000", "E-STRUCT-001", "E-STRUCT-002", "E-STRUCT-005", "E-STRUCT-006", "E-STRUCT-007", "E-STRUCT-010"}
)
WHOLE_NODE = "*"


class LiveOpError(ValueError):
    """A batch the room refuses; ``code`` is ``invalid`` (malformed) or ``structure`` (breaks the graph)."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


class GraphOp(BaseModel):
    """One edit of the working copy."""

    op: OpKind
    definition: str | None = Field(None, description="definition edited; the main one when omitted")
    node: str | None = Field(None, description="node uid or id (set_param, set_node, remove_node); layout key")
    param: str | None = Field(None, description="parameter name (set_param)")
    value: Any = Field(None, description="new value: param value, MGIR node, layout position or whole package")
    src: str | None = Field(None, description="edge source 'node:port' (add_edge, remove_edge)")
    dst: str | None = Field(None, description="edge target 'node:port'")


def parse_ops(raw: Any, limit: int) -> list[GraphOp]:
    if not isinstance(raw, list) or not raw:
        raise LiveOpError("'ops' must be a non-empty list of operations")
    if len(raw) > limit:
        raise LiveOpError(f"A batch holds at most {limit} operations")
    try:
        return [GraphOp.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise LiveOpError(f"Malformed operation: {exc.errors()[0]['msg']}") from exc


def touched(op: GraphOp) -> tuple[str, str, str] | None:
    """The (definition, node, field) an operation writes, for conflict detection; None for layout and whole packages."""
    definition = op.definition or ""
    if op.op == "set_param":
        return (definition, op.node or "", op.param or "")
    if op.op in ("set_node", "remove_node"):
        value = op.value if isinstance(op.value, dict) else {}
        return (definition, str(op.node or value.get("uid") or value.get("id") or ""), WHOLE_NODE)
    if op.op in ("add_edge", "remove_edge"):
        return (definition, (op.dst or "").split(":", 1)[0], "inputs")
    return None


def overlaps(a: tuple[str, str, str], b: tuple[str, str, str]) -> bool:
    return a[:2] == b[:2] and (a[2] == b[2] or WHOLE_NODE in (a[2], b[2]))


# ---- applying ----------------------------------------------------------------------------------------------------


def _definition_name(package: dict[str, Any], name: str | None) -> str:
    if name:
        if name not in package.get("definitions", {}):
            raise LiveOpError(f"The package has no definition '{name}'")
        return name
    submodels = package.get("submodels") or {}
    sub = submodels.get("model") or next(iter(submodels.values()), None)
    if not sub or sub.get("definition") not in package.get("definitions", {}):
        raise LiveOpError("The package has no main definition")
    return str(sub["definition"])


def _find(definition: dict[str, Any], key: str | None) -> dict[str, Any] | None:
    nodes: list[dict[str, Any]] = definition.get("nodes", [])
    return next((n for n in nodes if n.get("uid") == key), None) or next((n for n in nodes if n.get("id") == key), None)


def _apply_one(package: dict[str, Any], op: GraphOp) -> dict[str, Any]:
    if op.op == "replace_package":
        if not isinstance(op.value, dict):
            raise LiveOpError("replace_package needs the package as its value")
        return copy.deepcopy(op.value)
    name = _definition_name(package, op.definition)
    definition = package["definitions"][name]
    if op.op == "set_param":
        node = _find(definition, op.node)
        if node is None or not op.param:
            raise LiveOpError(f"Node '{op.node}' is not in the graph (someone may have removed it)")
        params = node.setdefault("params", {})
        if op.value is None:
            params.pop(op.param, None)
        else:
            params[op.param] = op.value
    elif op.op == "set_node":
        try:
            Node.model_validate(op.value)
            new = copy.deepcopy(op.value)
        except ValidationError as exc:
            raise LiveOpError(f"Invalid node: {exc.errors()[0]['msg']}") from exc
        nodes = definition.setdefault("nodes", [])
        index = next((i for i, n in enumerate(nodes) if n.get("id") == new["id"]), None)
        if index is None:
            nodes.append(new)
        else:
            nodes[index] = new
    elif op.op == "remove_node":
        node = _find(definition, op.node)
        if node is not None:
            node_id = node["id"]
            definition["nodes"] = [n for n in definition["nodes"] if n is not node]
            definition["edges"] = [
                e
                for e in definition.get("edges", [])
                if e["src"].split(":", 1)[0] != node_id and e["dst"].split(":", 1)[0] != node_id
            ]
            (package.get("layout") or {}).get(name, {}).pop(node_id, None)
    elif op.op in ("add_edge", "remove_edge"):
        if not op.src or not op.dst:
            raise LiveOpError(f"{op.op} needs src and dst")
        edges = definition.setdefault("edges", [])
        edge = {"src": op.src, "dst": op.dst}
        present = edge in edges
        if op.op == "add_edge" and not present:
            edges.append(edge)
        elif op.op == "remove_edge" and present:
            edges.remove(edge)
    elif op.op == "set_layout":
        if not op.node:
            raise LiveOpError("set_layout needs the layout key in 'node'")
        layout = package.setdefault("layout", {}).setdefault(name, {})
        if op.value is None:
            layout.pop(op.node, None)
        else:
            layout[op.node] = op.value
    return package


def apply_ops(package: dict[str, Any], ops: list[GraphOp], strict: bool = True) -> dict[str, Any]:
    """A new package with the operations applied in order (``package`` is not changed)."""
    result = copy.deepcopy(package)
    for op in ops:
        try:
            result = _apply_one(result, op)
        except LiveOpError:
            if strict:
                raise
    return result


def check_batch(before: dict[str, Any], after: dict[str, Any]) -> ModelPackage:
    """Validate the package a batch produces: MGIR schema, then no new breaking structure error (``LiveOpError``)."""
    try:
        model = ModelPackage.model_validate(after)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(p) for p in error["loc"])
        raise LiveOpError(f"The change makes the graph invalid ({where}: {error['msg']})") from exc

    def breaking(package: ModelPackage) -> set[tuple[str, str]]:
        return {(d.code, d.message) for d in analyze(package).diagnostics if d.code in BREAKING_CODES}

    new = breaking(model) - breaking(ModelPackage.model_validate(before))
    if new:
        raise LiveOpError(sorted(new)[0][1], code="structure")
    return model


# ---- what changed (the room's recent_changes and the "Asha changed heads" toast) ----------------------------------


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _nodes(package: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (name, n.get("uid") or n["id"]): n
        for name, definition in (package.get("definitions") or {}).items()
        for n in definition.get("nodes", [])
    }


def _incoming(package: dict[str, Any], name: str, node_id: str) -> list[tuple[str, str]]:
    edges = (package.get("definitions") or {}).get(name, {}).get("edges", [])
    return sorted((e["src"], e["dst"]) for e in edges if e["dst"].split(":", 1)[0] == node_id)


def _label(node: dict[str, Any]) -> str:
    try:
        return node_label(Node.model_validate(node))
    except ValidationError:
        return str(node.get("label") or node.get("id"))


def changes(before: dict[str, Any], after: dict[str, Any], author: dict[str, Any]) -> list[dict[str, Any]]:
    """LiveChange entries for every node a batch added, removed, changed or rewired."""
    at = datetime.now(UTC).isoformat()
    old, new = _nodes(before), _nodes(after)

    def entry(node: dict[str, Any], setting: str | None, was: str | None, now: str | None) -> dict[str, Any]:
        return {
            "author": author,
            "node_uid": node.get("uid") or node["id"],
            "node_label": _label(node),
            "setting": setting,
            "before": was,
            "after": now,
            "at": at,
        }

    out: list[dict[str, Any]] = []
    for key, node in new.items():
        if key not in old:
            out.append(entry(node, None, None, "added"))
            continue
        prior = old[key]
        params = {**prior.get("params", {}), **node.get("params", {})}
        for param in params:
            a, b = prior.get("params", {}).get(param), node.get("params", {}).get(param)
            if a != b:
                out.append(entry(node, param, None if a is None else _text(a), None if b is None else _text(b)))
        for field in ("op", "label", "note", "id"):
            if prior.get(field) != node.get(field):
                out.append(entry(node, field, _text(prior.get(field) or ""), _text(node.get(field) or "")))
        if _incoming(before, key[0], prior["id"]) != _incoming(after, key[0], node["id"]):
            out.append(entry(node, None, None, "rewired"))
    out.extend(entry(node, None, None, "removed") for key, node in old.items() if key not in new)
    return out
