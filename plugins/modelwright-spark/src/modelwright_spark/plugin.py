"""The plugin's entry point (group ``modelwright.plugins``): its manifest and ``register(context)``.

``register`` adds:

- the data-pipeline framework ``spark``: the table steps in ``ops.OPS`` and the text steps in ``text.OPS`` run on
  Spark, the others on the row engine,
  and the Code view writes them as PySpark code (``code.SPARK_CODE``); a build with ``fuse`` runs consecutive ones
  as one Spark plan (``run_chain``);
- the processing engine ``pyspark`` of the Preprocessing stage (text, ``preprocess``) and of the Featurize stage
  (image-caption data, ``featurize``), whose steps run on compute units of the ``spark`` environment.

It fails, and the Plugins page shows why, when Java is missing; disabling the plugin removes all of it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.core.engines.ml.processing_engines import ProcessingEngine, Report
from backend.core.features.data_pipelines.frameworks import DataFramework
from backend.core.features.data_pipelines.rows import Row, RunContext
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult
from backend.core.features.plugins.context import PluginContext
from backend.core.platform.config import settings
from modelwright_spark import bridge, text
from modelwright_spark.code import SPARK_CODE
from modelwright_spark.featurize import clean_pairs_spark
from modelwright_spark.ops import OPS as TABLE_OPS
from modelwright_spark.preprocess import SparkOptions, check_available, preprocess_spark

MANIFEST = {
    "name": "modelwright-spark",
    "version": "0.5.0",
    "description": "Apache Spark for data pipelines, text preprocessing and image-caption cleaning (local mode, or "
    "the cluster in SPARK_MASTER_URL).",
    "kinds": ["data_framework", "processing_engine"],
    "plugin_api": "1.0",
}
OPS = {**TABLE_OPS, **text.OPS}  # step id -> its Spark version
SPARK_ENVIRONMENT = "spark"  # compute units whose interpreter or image has this plugin and Java (D23 §10.3)


def run(step: StepDef, node_id: str, settings_: Any, rows: list[Row], ctx: RunContext) -> StepResult | None:
    """The data-pipeline framework's runner: the step's Spark version, or None for the row engine."""
    op = OPS.get(step.id)
    if op is None or not rows:
        return None
    return bridge.run_step(op, node_id, settings_, rows, ctx)


# Fill missing values marks the cells it fills (``native_bridge.FILLED``) for the row conversion, which a later step
# in the same plan could change: it is not fused (it runs on Spark on its own).
NOT_FUSED = frozenset({"fill_missing"})


def run_chain(chain: list[tuple[StepDef, str, Any]], rows: list[Row], ctx: RunContext) -> list[StepResult] | None:
    """A fused run of steps (a build with ``fuse``) as one Spark plan; None for no rows (the row engine runs them)."""
    if not rows:
        return None
    return bridge.run_chain([(OPS[step.id], node_id, settings_) for step, node_id, settings_ in chain], rows, ctx)


def _options(config: Any) -> SparkOptions:
    """Where a stage's Spark jobs run: the cluster in the settings, with the step's cores and memory."""
    return SparkOptions(
        master=settings.SPARK_MASTER_URL,
        cores=config.spark_cores,
        memory_gb=config.spark_memory_gb,
        conf={k.strip(): v.strip() for k, _, v in (e.partition("=") for e in settings.SPARK_CONF)},
    )


def preprocess_text(input_path: str, output_dir: Path, options: Any, config: Any, report: Report) -> dict[str, Any]:
    return preprocess_spark(input_path, output_dir, options, _options(config), report=report)


def featurize_image_text(dataset_path: str, output_dir: Path, config: Any, report: Report = None) -> dict[str, Any]:
    return clean_pairs_spark(
        dataset_path,
        output_dir,
        max_image_side=config.max_image_side,
        max_caption_chars=config.max_caption_chars,
        validation_split=config.validation_split,
        seed=config.seed,
        spark=_options(config),
        report=report,
    )


# The engine's own fields in the stage forms (the values live in the stage configs: spark_cores, spark_memory_gb).
FIELDS = (
    {
        "key": "spark_cores",
        "label": "Spark cores (local mode)",
        "type": "number",
        "min": 0,
        "max": 512,
        "step": 1,
        "default": 0,
        "helperText": "0 = every core of the unit",
    },
    {
        "key": "spark_memory_gb",
        "label": "Spark driver memory (GB)",
        "type": "number",
        "min": 0,
        "max": 1024,
        "default": 0,
        "helperText": "0 = Spark's default",
    },
)

SPARK = DataFramework(
    "spark",
    "Apache Spark",
    supports=lambda step: step.id in OPS,
    runner=run,
    finish=bridge.release,
    code=SPARK_CODE,
    fusable=lambda step: step.id in OPS and step.id not in NOT_FUSED,
    run_chain=run_chain,
)
PYSPARK = ProcessingEngine(
    "pyspark",
    "PySpark (Spark jobs)",
    preprocess_text=preprocess_text,
    featurize={"image_text": featurize_image_text},
    fields=FIELDS,
    environment=SPARK_ENVIRONMENT,
)


def register(context: PluginContext) -> None:
    check_available()  # PySpark and Java: a missing one fails the plugin with what to install
    context.register_data_framework(SPARK)
    context.register_processing_engine(PYSPARK)
