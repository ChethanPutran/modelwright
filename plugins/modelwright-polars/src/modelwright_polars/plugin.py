"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the framework ``polars``: the data-pipeline table steps in ``ops.OPS`` run on Polars, the others on
the row engine, and the Code view writes them as Polars code (``code.POLARS_CODE``). Disabling the plugin removes the
framework.
"""

from __future__ import annotations

from typing import Any

from backend.core.features.data_pipelines.frameworks import DataFramework
from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult
from backend.core.features.plugins.context import PluginContext
from modelwright_polars import bridge
from modelwright_polars.code import POLARS_CODE
from modelwright_polars.ops import OPS

MANIFEST = {
    "name": "modelwright-polars",
    "version": "0.2.0",
    "description": "Runs data-pipeline table steps on Polars, a fast columnar DataFrame library.",
    "kinds": ["data_framework"],
    "plugin_api": "1.0",
}


def run(step: StepDef, node_id: str, settings: Any, rows: list[Row], ctx: RunContext) -> StepResult | None:
    """The framework's runner: the step's Polars version, or None for the row engine."""
    op = OPS.get(step.id)
    if op is None or not rows:
        return None
    frame, plans = bridge.rows_to_frame(rows)
    done = op(node_id, settings, frame, ctx)
    return StepResult(bridge.frame_to_rows(done.frame, rows, plans, done), warnings=done.warnings)


POLARS = DataFramework("polars", "Polars", supports=lambda step: step.id in OPS, runner=run, code=POLARS_CODE)


def register(context: PluginContext) -> None:
    context.register_data_framework(POLARS)
