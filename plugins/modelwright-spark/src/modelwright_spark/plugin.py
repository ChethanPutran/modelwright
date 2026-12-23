"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds the framework ``spark``: the data-pipeline table steps in ``ops.OPS`` run on Spark, the others on the
row engine. It fails, and the Plugins page shows why, when Java is missing; disabling the plugin removes the framework.
"""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.modalities.text.preprocess_spark import check_available
from backend.core.features.data_pipelines.frameworks import DataFramework
from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult
from backend.core.features.plugins.context import PluginContext
from modelwright_spark import bridge
from modelwright_spark.ops import OPS

MANIFEST = {
    "name": "modelwright-spark",
    "version": "0.1.0",
    "description": "Runs data-pipeline table steps on Apache Spark (local mode, or the cluster in SPARK_MASTER_URL).",
    "kinds": ["data_framework"],
    "plugin_api": "1.0",
}


def run(step: StepDef, node_id: str, settings: Any, rows: list[Row], ctx: RunContext) -> StepResult | None:
    """The framework's runner: the step's Spark version, or None for the row engine."""
    op = OPS.get(step.id)
    if op is None or not rows:
        return None
    return bridge.run_step(op, node_id, settings, rows, ctx)


SPARK = DataFramework("spark", "Apache Spark", supports=lambda step: step.id in OPS, runner=run, finish=bridge.release)


def register(context: PluginContext) -> None:
    check_available()  # PySpark and Java: a missing one fails the plugin with what to install
    context.register_data_framework(SPARK)
