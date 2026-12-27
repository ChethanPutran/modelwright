"""What a new project made from a pipeline template starts with (ISS-0495): the template's own steps, all of them, on
a small generated dataset and with a Model Studio graph sized for it, so the project runs before the user brings data.

A template whose first step collects its own data (the text templates) needs no starter: only its pipeline is made.
"""

from __future__ import annotations

from dataclasses import replace

from backend.core.features.samples import data
from backend.core.features.samples.catalog import Sample, sample
from backend.core.pipeline.engine import templates

# Settings on top of the template's, per pipeline template id. The title and texts come from the template.
_HOUSE_PRICES = sample("house_prices")
_STARTERS: dict[str, Sample] = {
    "image_classifier": sample("shapes"),
    "tabular_classifier": replace(
        _HOUSE_PRICES, settings={**_HOUSE_PRICES.settings, "batch_inference": {"dataset_path": "{dataset}"}}
    ),
    # The next two train on what Featurize writes, so only that step names the dataset.
    "time_series_forecaster": Sample(
        id="time_series_forecaster",
        title="",
        modality="time_series",
        modality_label="Time series",
        description="",
        data_summary=f"{data.SERIES_ROWS:,} generated hours",
        estimate="",
        pipeline_template_id="time_series_forecaster",
        generate=data.hourly_load_csv,
        settings={
            "featurize": {"dataset_path": "{dataset}", "time_column": "timestamp", "target_column": "load"},
            "model_graph": {"model_graph": "{graph}"},
            "training": {"model_graph": "{graph}"},
        },
        graph_template="tcn_forecaster",
        task_id="forecasting",
    ),
    "keyword_spotting": Sample(
        id="keyword_spotting",
        title="",
        modality="audio",
        modality_label="Audio",
        description="",
        data_summary=f"{len(data.TONES) * data.CLIPS_PER_CLASS} generated clips",
        estimate="",
        pipeline_template_id="keyword_spotting",
        generate=data.tones_zip,
        settings={
            "featurize": {"dataset_path": "{dataset}"},
            "model_graph": {"model_graph": "{graph}"},
            "training": {"model_graph": "{graph}"},
        },
        graph_template="small_resnet_cnn",
        num_classes=len(data.TONES),
    ),
}


def starter(template_id: str) -> Sample:
    """The starting contents for a pipeline template. Raises TemplateNotFound, or ValueError for one that is not
    available yet."""
    template = templates.get_template(template_id)
    if template.disabled:
        raise ValueError(f"Template '{template_id}' is not available yet: {template.disabled_reason}")
    base = _STARTERS.get(template_id) or Sample(
        id=template_id,
        title="",
        modality=template.modality,
        modality_label=template.modality_label,
        description="",
        data_summary="",
        estimate="",
        pipeline_template_id=template_id,
        generate=None,
    )
    return replace(base, id=template_id, title=template.name, description=template.description, skip=())
