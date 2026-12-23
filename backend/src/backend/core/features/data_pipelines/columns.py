"""The columns that reach one step: what its settings form offers when it asks for a column name.

The graph is run on a small sample up to each of the step's inputs (not the step itself, which may not be set up yet)
and the columns of the rows that come out are listed with their type and a few of their values.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from backend.core.features.data_pipelines import engine, graph, profile
from backend.core.features.data_pipelines.rows import Row, RunContext

SAMPLE_VALUES = 8  # distinct values listed per column


def describe(rows: list[Row]) -> list[dict[str, Any]]:
    """``DataColumn`` of each column of ``rows``: name, type, missing count and the most common values."""
    out = []
    for name in profile.columns(rows):
        values = [row.fields.get(name) for row in rows]
        present = [v for v in values if v is not None and v != ""]
        common = [value for value, _ in Counter(str(v) for v in present).most_common(SAMPLE_VALUES)]
        out.append(
            {
                "name": name,
                "dtype": profile.dtype_of(values),
                "missing": len(values) - len(present),
                "values": common,
            }
        )
    return out


def input_columns(document: dict[str, Any], node_id: str, ctx: RunContext) -> dict[str, Any]:
    """``DataInputColumns`` of ``node_id``: the columns of the merged rows of its inputs, or why they are unknown."""
    graph.check_document(document)
    if node_id not in graph.nodes_by_id(document):
        raise graph.DocumentError(f"No step {node_id!r} in this pipeline", node_id)
    order = graph.topological_order(document)
    inputs = graph.inputs_of(document, node_id, order)
    if not inputs:
        return {"columns": [], "message": "Connect a step to this one to choose from its columns"}
    step = graph.step_of(graph.nodes_by_id(document)[node_id])
    if step.run_inputs is not None:  # a Join's pickers offer the columns of all its inputs
        inputs = graph.inputs_as_connected(document, node_id)
    rows: list[list[Row]] = []
    for source in inputs:
        run = engine.run_graph(document, source, ctx)
        if run.error is not None or source not in run.runs:
            reason = str(run.error) if run.error is not None else "did not run"
            return {"columns": [], "message": f"The columns are unknown until the steps before this one run: {reason}"}
        rows.append(run.rows(source))
    if step.run_inputs is not None:
        merged = [row for part in rows for row in part]
    else:
        merged = graph.merge(step.category, rows, append=step.appends_inputs)
    return {"columns": describe(merged), "message": None}
