"""The data-pipeline document: checks, order, how a step's inputs are merged, node summaries and the YAML view.

A document is ``{nodes: [{id, step, title, summary, settings, position}], edges: [{source, target}]}``. Rows flow along
edges. A step with several inputs merges them by row id: an output step takes every row of every input (a row in two
inputs keeps the version of the input further downstream), any other step takes the rows present in all inputs with
their values combined. That is how "Remove bad files" and "Labels from CSV" side by side feed one "Resize" step, and how
a "Split" and an "Augment" of its train rows both feed "Write dataset". A "Combine rows" step instead takes every row
of every input (real rows and generated ones, before a split).

Steps may be for some kinds of rows (``StepDef.modalities``): a source gives them, and ``stream_modalities`` follows
them along the edges. A connection is refused when a step is for kinds its input cannot hold (image steps after a
table file); a step or input whose kinds are not known (a generator) is never refused.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import yaml

from backend.core.features.data_pipelines import frameworks
from backend.core.features.data_pipelines.rows import Row, StepError
from backend.core.features.data_pipelines.steps import STEPS, StepDef
from backend.core.platform.first_party import install_hint, provider


class DocumentError(ValueError):
    """The document cannot be saved or run as it is; ``node_id`` and ``field`` say where, when known."""

    def __init__(self, message: str, node_id: str | None = None, field: str | None = None) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.field = field


def nodes_by_id(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(node["id"]): node for node in document.get("nodes") or []}


def step_of(node: dict[str, Any]) -> StepDef:
    step = STEPS.get(str(node.get("step")))
    if step is None:
        plugin = provider("data_step", str(node.get("step")))
        if plugin is not None:
            label = plugin.provides["data_step"][str(node.get("step"))]
            raise DocumentError(f"Step {node.get('id')!r}: for {label!r}, {install_hint(plugin)}", str(node.get("id")))
        raise DocumentError(
            f"Step {node.get('id')!r}: unknown step type {node.get('step')!r}; use one from GET /data-pipelines/steps "
            "(a step a plugin adds needs the plugin enabled)",
            str(node.get("id")),
        )
    return step


def _edges(document: dict[str, Any]) -> list[tuple[str, str]]:
    return [(str(e.get("source")), str(e.get("target"))) for e in document.get("edges") or []]


def topological_order(document: dict[str, Any]) -> list[str]:
    """Node ids, every step after its inputs (document order among equals); a cycle is a DocumentError."""
    ids = [str(node["id"]) for node in document.get("nodes") or []]
    incoming = {node_id: 0 for node_id in ids}
    edges = [(s, t) for s, t in _edges(document) if s in incoming and t in incoming]
    for _, target in edges:
        incoming[target] += 1
    order: list[str] = []
    ready = [node_id for node_id in ids if incoming[node_id] == 0]
    while ready:
        current = ready.pop(0)
        order.append(current)
        for source, target in edges:
            if source == current:
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)
        ready.sort(key=ids.index)
    if len(order) != len(ids):
        stuck = [node_id for node_id in ids if node_id not in order]
        raise DocumentError(f"The graph has a cycle through {', '.join(stuck)}", stuck[0])
    return order


def check_document(document: dict[str, Any]) -> None:
    """Ids unique, steps known and available, settings valid, edges between nodes, no cycle, one output at most."""
    problem = frameworks.check_framework(document)
    if problem:
        raise DocumentError(problem, field="framework")
    nodes = document.get("nodes") or []
    ids = [str(node.get("id") or "") for node in nodes]
    if any(not node_id for node_id in ids):
        raise DocumentError("Every step needs an id")
    duplicates = sorted({node_id for node_id in ids if ids.count(node_id) > 1})
    if duplicates:
        raise DocumentError(f"Step ids must be unique; repeated: {', '.join(duplicates)}", duplicates[0])
    outputs = []
    for node in nodes:
        step = step_of(node)
        if step.disabled:
            raise DocumentError(f"{step.name} cannot be used yet ({step.disabled_note})", str(node["id"]))
        try:
            step.parse(str(node["id"]), node.get("settings"))
        except StepError as exc:
            raise DocumentError(str(exc), exc.node_id, exc.field) from exc
        if step.category == "output":
            outputs.append(str(node["id"]))
    if len(outputs) > 1:
        raise DocumentError(f"A data pipeline writes one dataset; it has {len(outputs)} output steps", outputs[1])
    by_id = nodes_by_id(document)
    for source, target in _edges(document):
        for end in (source, target):
            if end not in by_id:
                raise DocumentError(f"Edge {source} -> {target}: no step {end!r}")
        if source == target:
            raise DocumentError(f"Step {source} cannot feed itself", source)
        if step_of(by_id[target]).category == "source":
            raise DocumentError(f"{by_id[target].get('title') or target} is a source and takes no input", target)
    streams = stream_modalities(document)
    for source, target in _edges(document):
        wanted = set(step_of(by_id[target]).modalities)
        given = streams[source]
        if wanted and given and not wanted & given:
            raise DocumentError(
                f"{by_id[target].get('title') or target} works on {_kinds(wanted)} rows, but "
                f"{by_id[source].get('title') or source} gives {_kinds(given)} rows",
                target,
            )


def _kinds(modalities: set[str] | frozenset[str]) -> str:
    return " or ".join(sorted(modalities))


def stream_modalities(document: dict[str, Any]) -> dict[str, frozenset[str]]:
    """The kinds of rows each step gives (empty: not known). A source gives its ``modalities``; another step gives the
    kinds of its inputs, narrowed to its own when it has some. A cycle is a DocumentError."""
    by_id = nodes_by_id(document)
    order = topological_order(document)
    streams: dict[str, frozenset[str]] = {}
    for node_id in order:
        step = step_of(by_id[node_id])
        own = frozenset(step.modalities)
        if step.category == "source":
            streams[node_id] = own
            continue
        inputs = [streams[source] for source in inputs_of(document, node_id, order)]
        given = frozenset().union(*inputs) if inputs and all(inputs) else frozenset()
        streams[node_id] = (given & own or own) if own and given else given
    return streams


def inputs_of(document: dict[str, Any], node_id: str, order: list[str]) -> list[str]:
    """The steps feeding ``node_id``, upstream first."""
    sources = {source for source, target in _edges(document) if target == node_id}
    return [n for n in order if n in sources]


def inputs_as_connected(document: dict[str, Any], node_id: str) -> list[str]:
    """The steps feeding ``node_id`` in the order their edges were drawn (a Join's first input is its left side)."""
    sources: list[str] = []
    for source, target in _edges(document):
        if target == node_id and source not in sources:
            sources.append(source)
    return sources


def ancestors(document: dict[str, Any], node_id: str) -> set[str]:
    """``node_id`` and every step upstream of it."""
    found = {node_id}
    frontier = [node_id]
    while frontier:
        current = frontier.pop()
        for source, target in _edges(document):
            if target == current and source not in found:
                found.add(source)
                frontier.append(source)
    return found


def output_node(document: dict[str, Any]) -> dict[str, Any] | None:
    """The 'Write dataset' step, if the document has one."""
    for node in document.get("nodes") or []:
        step = STEPS.get(str(node.get("step")))
        if step is not None and step.category == "output":
            return dict(node)
    return None


def check_runnable(document: dict[str, Any]) -> str:
    """The output step's id, when the document can be built: one output, fed by a source through every step."""
    check_document(document)
    output = output_node(document)
    if output is None:
        raise DocumentError("Add a 'Write dataset' step: a build writes its dataset")
    if not str((output.get("settings") or {}).get("dataset") or "").strip():
        raise DocumentError("Name the dataset to write in the 'Write dataset' step", str(output["id"]))
    order = topological_order(document)
    by_id = nodes_by_id(document)
    for node_id in ancestors(document, str(output["id"])):
        if step_of(by_id[node_id]).category != "source" and not inputs_of(document, node_id, order):
            raise DocumentError(f"{by_id[node_id].get('title') or node_id} has no input; connect a step to it", node_id)
    return str(output["id"])


def merge(category: str, inputs: list[list[Row]], append: bool = False) -> list[Row]:
    """Rows of several inputs (upstream first) as one input, by the rules in the module docstring; with ``append`` (a
    Combine rows step) every row of every input, a repeated id renamed ``<id>~in<k>`` so no row is lost."""
    if len(inputs) == 1:
        return inputs[0]
    if append:
        seen: set[str] = set()
        appended = []
        for index, rows in enumerate(inputs):
            for row in rows:
                row_id = row.id if row.id not in seen else f"{row.id}~in{index}"
                seen.add(row_id)
                appended.append(row if row_id == row.id else replace(row, id=row_id))
        return appended
    if category == "output":
        merged: dict[str, Row] = {}
        for rows in inputs:
            for row in rows:
                merged[row.id] = row  # dict order is first appearance; the value is the downstream version
        return list(merged.values())
    common = set.intersection(*({row.id for row in rows} for rows in inputs))
    versions: dict[str, list[Row]] = {}
    for rows in inputs:
        for row in rows:
            if row.id in common:
                versions.setdefault(row.id, []).append(row)
    out = []
    for row in inputs[0]:
        if row.id not in common:
            continue
        rows_of = versions[row.id]
        fields: dict[str, Any] = {}
        for version in rows_of:
            fields.update(version.fields)
        image = next((v.image for v in reversed(rows_of) if v.image is not None), None)
        variant = next((v.variant for v in reversed(rows_of) if v.variant is not None), None)
        audio = next((v.audio for v in reversed(rows_of) if v.audio is not None), None)
        out.append(Row(row.id, fields, image, variant, audio))
    return out


def with_summaries(document: dict[str, Any]) -> dict[str, Any]:
    """The document with each node's ``summary`` written from its settings (the line under its title)."""
    nodes = []
    for node in document.get("nodes") or []:
        step = step_of(node)
        summary = node.get("summary")
        if step.summary is not None:
            try:
                summary = step.summary(step.parse(str(node["id"]), node.get("settings")))
            except (StepError, ValueError):
                summary = node.get("summary")
        nodes.append({**node, "summary": summary})
    return {**document, "nodes": nodes}


def yaml_text(name: str, document: dict[str, Any]) -> str:
    """The YAML tab: the steps in run order with their inputs and settings."""
    order = topological_order(document)
    by_id = nodes_by_id(document)
    steps = []
    for node_id in order:
        node = by_id[node_id]
        entry: dict[str, Any] = {"id": node_id, "step": node["step"], "title": node.get("title") or node_id}
        upstream = inputs_of(document, node_id, order)
        if upstream:
            entry["inputs"] = upstream
        if node.get("settings"):
            entry["settings"] = node["settings"]
        steps.append(entry)
    text: str = yaml.safe_dump(
        {"name": name, "kind": "data", "framework": frameworks.framework_of(document), "steps": steps},
        sort_keys=False,
        allow_unicode=True,
    )
    return text
