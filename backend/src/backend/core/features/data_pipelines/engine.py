"""Runs a data graph up to one step: each step upstream of it, in order, on the rows its inputs produced.

Shared by previews (on a sample, with a time limit) and builds (every row, with pause and stop): the difference is in
``RunContext``. A step that cannot run stops the run; what ran before it is kept for the preview's diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backend.core.features.data_pipelines import frameworks, graph
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps import StepDef, StepResult


@dataclass
class NodeRun:
    node_id: str
    step: StepDef
    rows_in: list[Row] | None  # None for a source
    result: StepResult


@dataclass
class GraphRun:
    order: list[str]
    runs: dict[str, NodeRun] = field(default_factory=dict)
    error: StepError | None = None

    def rows(self, node_id: str) -> list[Row]:
        return self.runs[node_id].result.rows


def _execute(
    step: StepDef, framework: str, node_id: str, settings: Any, rows: list[Row], ctx: RunContext
) -> StepResult:
    """Run one step on the document's framework when the step has a version for it, else on the row engine."""
    chosen = frameworks.get_framework(framework)
    if chosen is not None and chosen.runner is not None and step.category != "source":
        result = chosen.runner(step, node_id, settings, rows, ctx)
        if result is not None:
            return result
    assert step.run is not None  # check_document refuses disabled steps
    return step.run(node_id, settings, rows, ctx)


def run_graph(
    document: dict[str, Any],
    target: str,
    ctx: RunContext,
    on_step: Callable[[int, int, str], None] | None = None,
) -> GraphRun:
    """Run every step up to ``target``. Raises DocumentError for a bad graph; a StepError ends up in ``error``."""
    graph.check_document(document)
    by_id = graph.nodes_by_id(document)
    if target not in by_id:
        raise graph.DocumentError(f"No step {target!r} in this pipeline")
    framework = frameworks.framework_of(document)
    full_order = graph.topological_order(document)
    upstream = graph.ancestors(document, target)
    run = GraphRun(order=[node_id for node_id in full_order if node_id in upstream])
    try:
        _run_steps(document, by_id, full_order, run, framework, ctx, on_step)
    finally:
        chosen = frameworks.get_framework(framework)
        if chosen is not None and chosen.finish is not None:
            chosen.finish()
    return run


def _run_steps(
    document: dict[str, Any],
    by_id: dict[str, Any],
    full_order: list[str],
    run: GraphRun,
    framework: str,
    ctx: RunContext,
    on_step: Callable[[int, int, str], None] | None,
) -> None:
    for index, node_id in enumerate(run.order):
        ctx.checkpoint()
        node = by_id[node_id]
        step = graph.step_of(node)
        try:
            settings = step.parse(node_id, node.get("settings"))
            inputs = graph.inputs_of(document, node_id, full_order)
            rows_in: list[Row] | None = None
            if step.category != "source" and not inputs:
                raise StepError(f"{node.get('title') or node_id} has no input; connect a step to it", node_id)
            if step.run_inputs is not None:  # a Join: each input's rows, in the order they were connected
                parts = [run.rows(source) for source in graph.inputs_as_connected(document, node_id)]
                rows_in = [row for part in parts for row in part]
                result = step.run_inputs(node_id, settings, parts, ctx)
            else:
                if step.category != "source":
                    rows_in = graph.merge(
                        step.category, [run.rows(source) for source in inputs], append=step.appends_inputs
                    )
                if step.run is None:  # check_document refuses disabled steps; kept for type narrowing
                    raise StepError(f"{step.name} cannot be used yet", node_id)
                result = _execute(step, framework, node_id, settings, rows_in or [], ctx)
        except StepError as exc:
            exc.node_id = exc.node_id or node_id
            run.error = exc
            return
        run.runs[node_id] = NodeRun(node_id, step, rows_in, result)
        if on_step is not None:
            on_step(index + 1, len(run.order), node_id)


def node_stats(run: GraphRun, cached_at: datetime | None) -> dict[str, dict[str, Any]]:
    """``DataNodeStats`` of every step that ran: rows in and out, the change, display text for other outputs.

    ``cached_at`` is an ISO string so the result can be stored as JSON.
    """
    stats = {}
    for node_id, node_run in run.runs.items():
        rows_in = len(node_run.rows_in) if node_run.rows_in is not None else None
        rows_out = len(node_run.result.rows)
        delta = rows_out - rows_in if rows_in is not None and rows_out != rows_in else None
        stats[node_id] = {
            "rows_in": rows_in,
            "rows_out": rows_out,
            "delta": delta,
            "outputs": node_run.result.outputs,
            "metrics": node_run.result.metrics,
            "cached_at": cached_at.isoformat() if cached_at else None,  # JSON-safe: stored in data_previews
        }
    return stats


def sampled_rows(run: GraphRun) -> int:
    """Rows the sources read."""
    return sum(len(r.result.rows) for r in run.runs.values() if r.step.category == "source")
