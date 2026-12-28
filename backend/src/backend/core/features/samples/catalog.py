"""The sample projects: what each generates and how its pipeline is built from a pipeline template.

``pipeline_template_id`` names a template of ``core/pipeline/engine/templates.py``; the sample keeps the template's
steps except ``skip``, fills ``settings`` per stage (``{dataset}`` and ``{graph}`` are replaced by the created
dataset's path and graph id) and, with ``graph_template``, saves a Model Studio graph sized for the data first.
``data_steps`` is a saved data pipeline that cleans the same data (``{dataset_id}`` is its source): the user can open,
change and build it; the training pipeline does not wait for it. The samples themselves are in ``library``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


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
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)  # per stage type, or per step key of the template
    skip: tuple[str, ...] = ()
    graph_template: str | None = None
    more_graphs: dict[str, str] = field(default_factory=dict)  # name in braces -> graph template, for a second model
    task_id: str = "classification"
    num_classes: int | None = None  # for data whose classes the graph template cannot read
    size_on_features: bool = False  # size the graph for what the pipeline's Featurize step makes of the data
    data_steps: tuple[tuple[str, str, dict[str, Any]], ...] = ()  # (data step id, title, settings), in a chain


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


def sample(sample_id: str) -> Sample:
    """One sample; raises SampleNotFoundError."""
    from backend.core.features.samples.library import SAMPLES

    found = next((s for s in SAMPLES if s.id == sample_id), None)
    if found is None:
        raise SampleNotFoundError(f"No sample project {sample_id!r}; see GET /sample-projects")
    return found


def sample_projects() -> list[dict[str, Any]]:
    """The SampleProject list; a sample whose pipeline template cannot be built here is listed as unavailable."""
    from backend.core.features.samples.library import SAMPLES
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
