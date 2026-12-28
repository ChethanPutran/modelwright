"""The plugin's templates and sample, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.samples.catalog import Sample
from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef, TemplateStepDef
from modelwright_timeseries import data_load

MODALITY_LABELS = {"time_series": "Time series"}

PIPELINE_TEMPLATES = [
    TemplateDef(
        id="time_series_forecaster",
        name="Time-series forecaster",
        summary="Windows of a series into a TCN that forecasts the next values.",
        description=(
            "Cut a series into windows, train a TCN graph from Model Studio to forecast the next values and "
            "evaluate it with MASE and sMAPE."
        ),
        modality="time_series",
        tags=["model studio", "forecasting", "time series"],
        chips=["Series", "Window", "Train", "Eval"],
        source="CSV or Parquet series",
        steps=[
            TemplateStepDef(key="window", stage="featurize", config={"modality": "timeseries"}, label="Windows"),
            TemplateStepDef(key="graph", stage="model_graph", label="TCN forecaster graph", kind="model"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "graph", "graph_task": "regression"},
                label="Train",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate (MASE, sMAPE)", kind="eval"),
        ],
        inputs=[
            TemplateInputDef(
                step="window", field="dataset_path", help="An uploaded series: one row per time step, numeric columns."
            ),
            TemplateInputDef(
                step="graph", field="model_graph", help="A graph saved in Model Studio (the TCN forecaster template)."
            ),
        ],
        provide="A table with one row per time step; the last numeric column is forecast unless you pick another.",
        estimate="About 2 min on the CPU for 10,000 steps",
    ),
]

SAMPLES = [
    Sample(
        id="hourly_load",
        title="Power demand",
        modality="time_series",
        modality_label="Time series",
        description="Forecast the next hour of a power station's load from the last day.",
        data_summary=f"{data_load.SERIES_ROWS:,} generated hours",
        estimate="under a minute on CPU",
        pipeline_template_id="time_series_forecaster",
        generate=data_load.hourly_load_csv,
        settings={
            "featurize": {"dataset_path": "{dataset}", "time_column": "timestamp", "target_column": "load"},
            "model_graph": {"model_graph": "{graph}"},
            "training": {
                "model_graph": "{graph}",
                "num_epochs": 40,
                "max_steps": 0,
                "learning_rate": 0.003,
                "early_stopping_patience": 10,
            },
        },
        graph_template="tcn_forecaster",
        task_id="forecasting",
    ),
]
