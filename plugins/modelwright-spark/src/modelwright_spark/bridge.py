"""Rows <-> Spark DataFrames, and the Spark session a data-pipeline step runs on (plugin ``modelwright-spark``).

The frame has the position column ``POS`` and one typed column per field (see ``native_bridge``). Spark does not keep
row order, so a step that reorders rows writes the new order to ``ORD`` and the rows come back sorted by it (or by
``POS``). The session is the one the preprocessing engine uses (``SPARK_MASTER_URL`` and ``SPARK_CONF`` from the
settings; empty = local mode inside this process). It is stopped when the graph's run ends (``release``).

Rows pass through the driver between steps: each step ships its input rows to Spark and collects the result. What
Spark spreads over cores or machines is the work of a step, not the pipeline's data.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from backend.core.features.data_pipelines.native_bridge import (
    ORD,
    POS,
    SRC,
    ColumnPlan,
    column_order,
    column_values,
    plan_column,
    result_rows,
)
from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import NativeResult, StepResult, StepRunNative
from backend.core.platform.config import settings
from modelwright_spark.preprocess import _SESSION_LOCK, SparkOptions, spark_session

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

logger = logging.getLogger(__name__)
APP_NAME = "modelwright-data-pipeline"
_started = False  # this module created the process's session, so it stops it


def spark_options() -> SparkOptions:
    return SparkOptions(
        master=settings.SPARK_MASTER_URL,
        conf={k.strip(): v.strip() for k, _, v in (e.partition("=") for e in settings.SPARK_CONF)},
    )


def _types() -> dict[str, Any]:
    from pyspark.sql import types

    return {
        "str": types.StringType(),
        "int": types.LongType(),
        "float": types.DoubleType(),
        "bool": types.BooleanType(),
    }


def rows_to_frame(spark: SparkSession, rows: list[Row]) -> tuple[DataFrame, dict[str, ColumnPlan]]:
    from pyspark.sql.types import LongType, StructField, StructType

    types = _types()
    names = column_order(rows)
    plans = {name: plan_column([row.fields.get(name) for row in rows]) for name in names}
    columns = {name: column_values(rows, name, plans[name]) for name in names}
    schema = StructType(
        [StructField(POS, LongType(), False), *[StructField(name, types[plans[name].kind]) for name in names]]
    )
    data = [(index, *[columns[name][index] for name in names]) for index in range(len(rows))]
    return spark.createDataFrame(data, schema), plans


def frame_to_rows(frame: DataFrame, rows: list[Row], plans: dict[str, ColumnPlan], done: NativeResult) -> list[Row]:
    ordered = frame.orderBy(ORD if ORD in frame.columns else POS)
    return result_rows((record.asDict() for record in ordered.collect()), rows, plans, done)


def run_step(run: StepRunNative, node_id: str, step_settings: Any, rows: list[Row], ctx: RunContext) -> StepResult:
    """Run a step's Spark version on ``rows``; the session is created on first use and kept until ``release``."""
    global _started
    ctx.checkpoint()
    with _SESSION_LOCK:
        spark = spark_session(spark_options(), APP_NAME)
        _started = True
        spark.conf.set("spark.sql.caseSensitive", "true")  # column names are case-sensitive in rows
        frame, plans = rows_to_frame(spark, rows)
        done: NativeResult = run(node_id, step_settings, frame, ctx)
        result = frame_to_rows(done.frame, rows, plans, done)
    ctx.checkpoint()
    return StepResult(result, warnings=done.warnings)


Op = Any  # an ``ops.OPS`` function: (node id, settings, frame, context) -> NativeResult


def run_chain(chain: list[tuple[Op, str, Any]], rows: list[Row], ctx: RunContext) -> list[StepResult]:
    """Consecutive steps as one plan (a fused build): ``rows`` enter Spark once and the last step's rows leave once.

    ``SRC`` keeps each row's position in ``rows``; ``POS`` is renumbered after a step that reorders rows, so a later
    step that keeps the first of equal rows (Remove duplicate rows, near duplicates) sees them in the new order, as it
    would on rows passed between steps. Renames compose, so untouched cells get their original values back.
    """
    from pyspark.sql import functions as F

    global _started
    results: list[StepResult] = []
    renamed: dict[str, str] = {}  # column -> the input column it came from
    with _SESSION_LOCK:
        spark = spark_session(spark_options(), APP_NAME)
        _started = True
        spark.conf.set("spark.sql.caseSensitive", "true")
        frame, plans = rows_to_frame(spark, rows)
        frame = frame.withColumn(SRC, F.col(POS))
        for op, node_id, step_settings in chain:
            ctx.checkpoint()
            done: NativeResult = op(node_id, step_settings, frame, ctx)
            frame = done.frame
            if ORD in frame.columns:
                frame = frame.withColumn(POS, F.col(ORD) - 1).drop(ORD)
            if done.renamed:
                renamed = {new: renamed.get(source, source) for new, source in done.renamed.items()}
            results.append(StepResult([], warnings=done.warnings))
        records = sorted((record.asDict() for record in frame.collect()), key=lambda r: r[POS])
    for record in records:
        record[POS] = record.pop(SRC)
    ctx.checkpoint()
    last = results[-1]
    results[-1] = StepResult(result_rows(records, rows, plans, NativeResult(None, renamed=renamed)), warnings=last.warnings)
    return results


def release() -> None:
    """Stop the session this module started (the end of a graph run); a no-op when none was."""
    global _started
    with _SESSION_LOCK:
        if not _started:
            return
        _started = False
        from pyspark.sql import SparkSession

        session = SparkSession.getActiveSession()
        if session is not None:
            session.stop()
