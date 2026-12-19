"""Ways to start a new project, shown on the projects home (``GET /projects/templates``).

A template only says where the new project opens and, for the pipeline builder, which stage it starts with; it
creates nothing else. The UI renders this list as it comes.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class BuilderPrefill(BaseModel):
    stage: str = Field(..., description="Stage id from GET /pipelines/stages to select in the builder")
    config: dict[str, Any] = Field(default_factory=dict, description="Starting settings of that stage")


class ProjectTemplate(BaseModel):
    id: str
    label: str
    description: str
    subtitle: str = Field(..., description="Short line for the New Project sheet's tiles")
    icon: str = Field(..., description="Icon key the UI maps to a picture: canvas, image, table or text")
    path: str = Field(..., description="App page the new project opens on")
    prefill: BuilderPrefill | None = None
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
        path="/datasets",
    ),
    ProjectTemplate(
        id="tabular",
        label="Tabular model",
        description="CSV or Parquet → classifier or regressor → batch predictions.",
        subtitle="Table → predictions",
        icon="table",
        path="/datasets",
    ),
    ProjectTemplate(
        id="time_series",
        label="Time series",
        description="Forecast a signal from a table of timestamped values.",
        subtitle="Forecast a signal",
        icon="table",
        path="/datasets",
        home=False,
    ),
    ProjectTemplate(
        id="language",
        label="Language model",
        description="Train a tokenizer and a small model, or fine-tune one with LoRA.",
        subtitle="Train or fine-tune",
        icon="text",
        path="/dashboard?tab=builder",
        prefill=BuilderPrefill(stage="data_collection"),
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
