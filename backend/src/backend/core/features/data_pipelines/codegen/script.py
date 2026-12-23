"""``write_script``: a data pipeline as a script for its framework (the editor's Code view).

The steps come in run order, each assigning its result to a variable named after it. A step the framework runs is
its writer's code. Any other step (a source, an image step, a split, an output, a step with several inputs) runs
on the built-in engine; it shows as comments with its settings, and its variable is ``...``. The script is valid
Python, so it can be read, copied and completed by hand; Modelwright does not run it.
"""

from __future__ import annotations

import re
from typing import Any

from backend.core.features.data_pipelines import frameworks, graph
from backend.core.features.data_pipelines.codegen.writer import CodeWriter
from backend.core.features.data_pipelines.rows import StepError

NOT_AN_IDENTIFIER = re.compile(r"\W")


def _variables(order: list[str], prefix: str) -> dict[str, str]:
    """A distinct Python name for each step's result: the prefix and the node id."""
    taken: set[str] = set()
    out: dict[str, str] = {}
    for node_id in order:
        base = f"{prefix}_{NOT_AN_IDENTIFIER.sub('_', node_id)}"
        name, n = base, 2
        while name in taken:
            name, n = f"{base}_{n}", n + 1
        taken.add(name)
        out[node_id] = name
    return out


def _comment(text: str) -> str:
    return " ".join(str(text).split())


def _built_in(node: dict[str, Any], variable: str, inputs: list[str]) -> list[str]:
    lines = [
        f"#   {key}: {_comment(value)}"
        for key, value in (node.get("settings") or {}).items()
        if value not in ("", None)
    ]
    source = f"  # from {', '.join(inputs)}" if inputs else ""
    return ["# Runs on the built-in engine.", *lines, f"{variable} = ...{source}"]


def _framework_code(writer: CodeWriter, node: dict[str, Any], variable: str, source: str) -> list[str]:
    step = graph.step_of(node)
    write = writer.steps[step.id]
    try:
        return write(step.parse(str(node["id"]), node.get("settings")), source, variable)
    except StepError as exc:
        return [f"# Not complete: {_comment(str(exc))}", f"{variable} = {source}"]


def write_script(name: str, document: dict[str, Any]) -> str:
    """The pipeline as a script for ``document``'s framework; an unknown framework or a cycle is a DocumentError."""
    problem = frameworks.check_framework(document)
    if problem:
        raise graph.DocumentError(problem, field="framework")
    chosen = frameworks.get_framework(frameworks.framework_of(document))
    assert chosen is not None  # checked above
    if chosen.code is None:
        raise graph.DocumentError(f"The {chosen.label} framework has no Code view", field="framework")
    writer = chosen.code
    order = graph.topological_order(document)
    by_id = graph.nodes_by_id(document)
    variables = _variables(order, writer.variable)
    header = [
        f'"""{_comment(name)}: the data pipeline as a {chosen.label} script, written by Modelwright.',
        "",
        f"Steps without a {chosen.label} version (sources, image steps, splits, outputs) run on the built-in engine:",
        "here they are comments, and ``...`` stands for their rows. The code follows the steps' rules for usual data;",
        "the step descriptions give the exact ones.",
        '"""',
        "",
    ]
    body: list[str] = []
    for number, node_id in enumerate(order, 1):
        node = by_id[node_id]
        step = graph.step_of(node)
        inputs = graph.inputs_of(document, node_id, order)
        body += ["", f"# {number}. {_comment(node.get('title') or node_id)} ({step.name})"]
        if step.id in writer.steps and chosen.supports(step) and len(inputs) == 1:
            body += _framework_code(writer, node, variables[node_id], variables[inputs[0]])
        else:
            body += _built_in(node, variables[node_id], [variables[i] for i in inputs])
    return "\n".join([*header, writer.prelude.rstrip(), "", *body]) + "\n"
