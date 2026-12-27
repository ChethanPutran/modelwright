"""The sample projects: what each generates and how its pipeline is built from a pipeline template.

``pipeline_template_id`` names a template of ``core/pipeline/engine/templates.py``; the sample keeps the template's
steps except ``skip``, fills ``settings`` per stage (``{dataset}`` and ``{graph}`` are replaced by the created
dataset's path and graph id) and, with ``graph_template``, saves a Model Studio graph sized for the data first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from backend.core.features.samples import data


class SampleNotFoundError(LookupError):
    """No sample with that id."""


@dataclass(frozen=True)
class Sample:
    id: str
    title: str
    modality: str
    modality_label: str
    description: str
    data_summary: str
    estimate: str
    pipeline_template_id: str
    generate: Callable[[], tuple[str, bytes]] | None  # None: the pipeline collects its own data
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip: tuple[str, ...] = ()
    graph_template: str | None = None
    task_id: str = "classification"
    num_classes: int | None = None  # for data whose classes the graph template cannot read


@dataclass(frozen=True)
class Guide:
    """A guided project: the user is told a problem (``story``) and then builds its solution step by step (``steps``)
    with the app's real screens and buttons; the step fields are described on ``GuidedStep`` in
    ``api/schemas/workspace.py``.

    ``sample`` holds its data, its model graph and the settings of the stages the user adds. With ``imports_data`` the
    user downloads the data and imports it; otherwise the project starts with it. ``materials`` is what the steps'
    buttons fill in or send. Names in braces, such as ``{recipe}``, are what the user has made by then; the UI fills
    them in.
    """

    sample: Sample
    picture: str
    story: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    finish: dict[str, str]
    imports_data: bool = False
    materials: Callable[[], dict[str, Any]] = dict


def instruction(text: str, *controls: str) -> dict[str, Any]:
    """One instruction of a guided step; ``controls`` are names of buttons and fields as the page shows them."""
    return {"text": text, "controls": list(controls)}


SAMPLES: list[Sample] = [
    Sample(
        id="shapes",
        title="Shapes",
        modality="vision",
        modality_label="Images",
        description="Tell circles from squares with a small CNN built in Model Studio.",
        data_summary=f"{2 * data.SHAPE_IMAGES_PER_CLASS} generated images",
        estimate="a few minutes on CPU",
        pipeline_template_id="image_classifier",
        generate=data.shapes_zip,
        settings={
            "model_graph": {"model_graph": "{graph}"},
            "training": {"model_graph": "{graph}", "dataset_path": "{dataset}", "num_epochs": 3},
            "evaluation": {"dataset_path": "{dataset}"},
        },
        skip=("optimization", "deployment"),
        graph_template="small_resnet_cnn",
    ),
    Sample(
        id="house_prices",
        title="House prices",
        modality="tabular",
        modality_label="Tabular",
        description="Predict a house's price from eight columns with an MLP regressor.",
        data_summary=f"{data.HOUSE_ROWS:,} generated rows",
        estimate="about a minute on CPU",
        pipeline_template_id="tabular_classifier",
        generate=data.house_prices_csv,
        settings={
            "model_graph": {"model_graph": "{graph}"},
            "training": {
                "model_graph": "{graph}",
                "dataset_path": "{dataset}",
                "graph_task": "regression",
                "target_column": "price",
            },
            "evaluation": {"dataset_path": "{dataset}"},
        },
        skip=("batch_inference",),
        graph_template="mlp_regressor",
        task_id="regression",
    ),
    Sample(
        id="tiny_stories",
        title="Tiny stories",
        modality="text",
        modality_label="Text",
        description="Train a tokenizer and a small language model from scratch on short generated stories.",
        data_summary=f"{data.STORY_LINES:,} generated stories",
        estimate="several minutes on CPU",
        pipeline_template_id="language_model_from_scratch",
        generate=data.stories_jsonl,
        settings={
            "preprocessing": {"input_path": "{dataset}"},
            "tokenization": {"vocab_size": "2000"},
            "training": {"max_steps": 200},
        },
        skip=("data_collection", "optimization"),
    ),
]


def sample(sample_id: str) -> Sample:
    """One sample; raises SampleNotFoundError."""
    found = next((s for s in SAMPLES if s.id == sample_id), None)
    if found is None:
        raise SampleNotFoundError(f"No sample project {sample_id!r}; see GET /sample-projects")
    return found


def sample_projects() -> list[dict[str, Any]]:
    """The SampleProject list; a sample whose pipeline template cannot be built here is listed as unavailable."""
    from backend.core.pipeline.engine import templates

    out = []
    for s in SAMPLES:
        try:
            templates.instantiate(s.pipeline_template_id)
            available, reason = True, None
        except (LookupError, ValueError) as exc:
            available, reason = False, str(exc)
        out.append(
            {
                "id": s.id,
                "title": s.title,
                "modality": s.modality,
                "modality_label": s.modality_label,
                "description": s.description,
                "data_summary": s.data_summary,
                "estimate": s.estimate,
                "pipeline_template_id": s.pipeline_template_id,
                "available": available,
                "unavailable_reason": reason,
            }
        )
    return out
