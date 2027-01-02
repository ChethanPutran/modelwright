"""Saved pipelines: checking a canvas document, turning it into a runnable pipeline, its latest run and its code view.

A document is ``{nodes: [{id, type, name, summary, settings, position, draft}], edges: [{source, target, input}]}``
(the Workspace contract, d21). Runs started from a saved pipeline record its id as ``pipeline_id`` on the run.
"""

from __future__ import annotations

import pprint
from typing import Any

import yaml

from backend.core.features.workspace.runs import CANVAS_NODE_STATUS, CANVAS_RUN_STATUS, step_fraction
from backend.core.pipeline.engine.control import PAUSED

LOG_TAIL_LINES = 10
EPOCH_SETTINGS = ("num_epochs", "epochs", "num_train_epochs")


class DefinitionError(ValueError):
    """The document cannot be saved as it is; the message says what to fix."""


class CodeFormatUnavailableError(ValueError):
    """The code view cannot be written in the asked format yet."""


def stage_ids() -> set[str]:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    return {str(stage["id"]) for stage in stage_catalog()}


def check_document(document: dict[str, Any], known_types: set[str]) -> None:
    """Node ids are unique, node types are catalog stages and edges join nodes of the document."""
    nodes = document.get("nodes") or []
    ids = [str(node.get("id")) for node in nodes]
    duplicates = sorted({node_id for node_id in ids if ids.count(node_id) > 1})
    if duplicates:
        raise DefinitionError(f"Step ids must be unique; repeated: {', '.join(duplicates)}")
    unknown = sorted({str(node.get("type")) for node in nodes} - known_types)
    if unknown:
        raise DefinitionError(f"Unknown stage type(s) {', '.join(unknown)}; use a stage id from GET /pipelines/stages")
    for edge in document.get("edges") or []:
        for end in ("source", "target"):
            if edge.get(end) not in ids:
                raise DefinitionError(f"Edge {edge.get('source')} -> {edge.get('target')}: no step {edge.get(end)!r}")


def pipeline_json(name: str, document: dict[str, Any]) -> dict[str, Any]:
    """The ``pipeline_json`` that ``POST /pipelines/execute`` runs; draft nodes (not applied yet) are left out."""
    nodes = [node for node in document.get("nodes") or [] if not node.get("draft")]
    kept = {node["id"] for node in nodes}
    return {
        "name": name,
        "nodes": [
            {
                "id": n["id"],
                "type": n["type"],
                "name": n.get("name") or n["id"],
                "config": dict(n.get("settings") or {}),
            }
            for n in nodes
        ],
        "edges": [
            {"source": e["source"], "target": e["target"]}
            for e in document.get("edges") or []
            if e.get("source") in kept and e.get("target") in kept
        ],
        **({"repeats": document["repeats"]} if document.get("repeats") else {}),
    }


def python_code(name: str, document: dict[str, Any]) -> str:
    """The pipeline as ``modelwright`` SDK code: a ``Pipeline`` with its steps, then a run (ISS-0101)."""
    depends: dict[str, list[str]] = {}
    for edge in document.get("edges") or []:
        depends.setdefault(edge["target"], []).append(edge["source"])
    lines = ["from modelwright import Client, Pipeline", "", f"pipeline = Pipeline({name!r})"]
    for node in document.get("nodes") or []:
        if node.get("draft"):
            continue  # not applied yet: the run leaves it out too
        arguments = [repr(node["id"]), repr(node["type"])]
        if node.get("name") and node["name"] != node["id"]:
            arguments.append(f"name={node['name']!r}")
        if node.get("settings"):
            arguments.append(f"settings={pprint.pformat(node['settings'], width=100, sort_dicts=False)}")
        if depends.get(node["id"]):
            arguments.append(f"depends_on={depends[node['id']]!r}")
        lines.append(f"pipeline.add_step({', '.join(arguments)})")
    for repeat in document.get("repeats") or []:
        arguments = [f"{key}={value!r}" for key, value in repeat.items() if value not in (None, [], False)]
        lines.append(f"pipeline.add_repeat({', '.join(arguments)})")
    lines += [
        "",
        "client = Client()  # MW_URL, MW_TOKEN and MW_PROJECT from the environment",
        "run = client.pipelines.run(pipeline)",
        "print(client.runs.wait(run['execution_id'])['status'])",
        "",
    ]
    return "\n".join(lines)


def code(name: str, document: dict[str, Any], fmt: str) -> str:
    """The code view: YAML is the document, Python is the SDK program that builds and runs it."""
    if fmt == "python":
        return python_code(name, document)
    if fmt != "yaml":
        raise CodeFormatUnavailableError(f"Unknown code format {fmt!r}; use yaml or python")
    depends: dict[str, list[str]] = {}
    for edge in document.get("edges") or []:
        depends.setdefault(edge["target"], []).append(edge["source"])
    steps = []
    for node in document.get("nodes") or []:
        step: dict[str, Any] = {"id": node["id"], "type": node["type"], "name": node.get("name") or node["id"]}
        if depends.get(node["id"]):
            step["depends_on"] = depends[node["id"]]
        if node.get("settings"):
            step["settings"] = node["settings"]
        if node.get("draft"):
            step["draft"] = True
        steps.append(step)
    pipeline: dict[str, Any] = {"name": name, "steps": steps}
    if document.get("repeats"):
        pipeline["repeats"] = document["repeats"]
    text: str = yaml.safe_dump(pipeline, sort_keys=False, allow_unicode=True)
    return text


def _epochs(step: dict[str, Any]) -> tuple[int | None, int | None]:
    series = [p for p in step.get("metric_series") or [] if isinstance(p, dict)]
    epoch = next((p["epoch"] for p in reversed(series) if isinstance(p.get("epoch"), (int, float))), None)
    settings = step.get("settings") or {}
    epochs = next((settings[k] for k in EPOCH_SETTINGS if isinstance(settings.get(k), int)), None)
    return (int(epoch) if epoch is not None else None), epochs


def _canvas_node(step: dict[str, Any]) -> str:
    node_id = str(step.get("node_id"))
    number = (step.get("repeat") or {}).get("round", 1)
    return node_id.removesuffix(f"-r{number}") if number > 1 else node_id


def run_state(run: dict[str, Any], log_tail: list[str]) -> dict[str, Any]:
    """The run drawn over the canvas (PipelineRunState), by step id; the run's steps are the document's nodes."""
    steps = run.get("steps") or []
    nodes: dict[str, dict[str, Any]] = {}
    first_waiting = True
    for step in steps:
        status = CANVAS_NODE_STATUS.get(str(step.get("status")), "waiting")
        if status == "running" and step.get("control") == PAUSED:
            status = "paused"
        state: dict[str, Any] = {"status": status}
        if status == "waiting" and first_waiting and CANVAS_RUN_STATUS.get(str(run.get("status"))) == "running":
            dependencies = step.get("depends_on") or []
            done = {s.get("node_id") for s in steps if s.get("status") == "completed"}
            if all(d in done for d in dependencies):
                state["status"] = "queued"
                first_waiting = False
        if status in ("running", "paused"):
            state["progress"] = step_fraction(step)
            state["epoch"], state["epochs"] = _epochs(step)
        nodes[_canvas_node(step)] = state  # a later round of a repeat is drawn on the group's own step
    active = [i for i, s in enumerate(steps) if s.get("status") in ("running", "completed", "failed", "cancelled")]
    running = [i for i, s in enumerate(steps) if s.get("status") == "running"]
    position = (running[0] if running else active[-1] if active else 0) + 1
    return {
        "execution_id": str(run.get("execution_id")),
        "status": CANVAS_RUN_STATUS.get(str(run.get("status")), "running"),
        "started_at": run.get("started_at"),
        "step": min(position, max(len(steps), 1)),
        "steps": len(steps),
        "nodes": nodes,
        "log_tail": log_tail[-LOG_TAIL_LINES:],
    }


def running_step(run: dict[str, Any]) -> str | None:
    """The node id whose log the canvas tails: the running step, else the last one that ran."""
    steps = run.get("steps") or []
    running = next((s for s in steps if s.get("status") == "running"), None)
    if running:
        return str(running.get("node_id"))
    ran = [s for s in steps if s.get("status") in ("completed", "failed", "cancelled")]
    return str(ran[-1].get("node_id")) if ran else None
