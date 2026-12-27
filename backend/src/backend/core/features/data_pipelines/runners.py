"""How one step runs on a DataFrame framework (Strategy): a runner returns the step's result, or None when the step
has no version for that framework and the row engine runs it. The built-in pandas runner is here; a plugin framework
(Polars, Spark) brings its own (``frameworks.DataFramework.runner``), so the engine does not change for a new framework.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.core.features.data_pipelines import pandas_bridge
from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult

Runner = Callable[[StepDef, str, Any, list[Row], RunContext], StepResult | None]
# A run of consecutive steps as one plan (a build with ``fuse``): (each step with its node id and settings, the first
# step's input rows, context) -> one result per step, only the last holding rows; None: run them one by one.
ChainRunner = Callable[[list[tuple[StepDef, str, Any]], list[Row], RunContext], list[StepResult] | None]


def run_pandas(step: StepDef, node_id: str, settings: Any, rows: list[Row], ctx: RunContext) -> StepResult | None:
    if step.run_pandas is None:
        return None
    frame = pandas_bridge.rows_to_frame(rows)
    ctx.checkpoint()
    frame = step.run_pandas(node_id, settings, frame, ctx)
    return StepResult(pandas_bridge.frame_to_rows(frame, rows, ctx.checkpoint))
