"""Ways to start a new project, shown on the projects home (``GET /projects/templates``).

A template with a ``pipeline_template_id`` creates that pipeline (and its starting data and model) in the new project,
which then opens on it; the others only say where the project opens. The UI renders this list as it comes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProjectTemplate(BaseModel):
    id: str
    label: str
    description: str
    subtitle: str = Field(..., description="Short line for the New Project sheet's tiles")
    icon: str = Field(..., description="Icon key the UI maps to a picture: canvas, image, table or text")
    path: str = Field(..., description="App page the new project opens on when no pipeline is created")
    pipeline_template_id: str | None = Field(
        default=None, description="Template of GET /pipelines/templates created in the new project"
    )
    home: bool = Field(
        default=True, description="Shown as a start card on the projects home (else only in the New Project sheet)"
    )
    kind: Literal["start", "copy"] = Field(default="start", description="copy: start from another project's pipelines")
    disabled: bool = Field(default=False, description="Listed but not available yet")
    disabled_reason: str | None = Field(default=None, description="Why it is not available, when disabled")


PROJECT_TEMPLATES: list[ProjectTemplate] = [
    ProjectTemplate(
        id="empty",
        label="Empty canvas",
        description="Drag stages in and wire them yourself.",
        subtitle="Wire stages yourself",
        icon="canvas",
        path="/dashboard?tab=builder",
    ),
    ProjectTemplate(
        id="image",
        label="Image classifier",
        description="Image folder → graph from Model Studio → evaluate → deploy.",
        subtitle="Images → graph → deploy",
        icon="image",
        path="/dashboard?tab=builder",
        pipeline_template_id="image_classifier",
    ),
    ProjectTemplate(
        id="tabular",
        label="Tabular model",
        description="CSV or Parquet → classifier or regressor → batch predictions.",
        subtitle="Table → predictions",
        icon="table",
        path="/dashboard?tab=builder",
        pipeline_template_id="tabular_classifier",
    ),
    ProjectTemplate(
        id="time_series",
        label="Time series",
        description="Forecast a signal from a table of timestamped values.",
        subtitle="Forecast a signal",
        icon="table",
        path="/dashboard?tab=builder",
        pipeline_template_id="time_series_forecaster",
        home=False,
    ),
    ProjectTemplate(
        id="language",
        label="Language model",
        description="Train a tokenizer and a small model, or fine-tune one with LoRA.",
        subtitle="Train or fine-tune",
        icon="text",
        path="/dashboard?tab=builder",
        pipeline_template_id="language_model_from_scratch",
    ),
    ProjectTemplate(
        id="copy",
        label="Copy a project",
        description="Start from another project's pipelines, without its data.",
        subtitle="Pipelines, not data",
        icon="canvas",
        path="/dashboard?tab=builder",
        home=False,
        kind="copy",
        disabled=True,
        disabled_reason="Coming soon: projects cannot be copied yet",
    ),
]
