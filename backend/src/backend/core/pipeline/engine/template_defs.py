"""What a pipeline template is: its steps, and the inputs the user gives (the gallery's texts included)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TemplateStepDef(BaseModel):
    key: str = Field(description="Step id within the template")
    stage: str = Field(description="Stage id from GET /pipelines/stages")
    config: dict[str, Any] = Field(default_factory=dict, description="Starting settings; the catalog fills the rest")
    label: str | None = Field(default=None, description="What the step does in this template; default the stage name")
    kind: str | None = Field(default=None, description="Short role shown next to the step (train, eval, deploy, ...)")


class TemplateInputDef(BaseModel):
    step: str = Field(description="Key of the step the input belongs to")
    field: str = Field(description="Field key in that stage's settings")
    help: str = Field(description="What to give, in a sentence")


class TemplateDef(BaseModel):
    id: str
    name: str
    description: str
    modality: str
    tags: list[str] = Field(default_factory=list)
    steps: list[TemplateStepDef]
    inputs: list[TemplateInputDef] = Field(default_factory=list)
    disabled_reason: str | None = None
    summary: str = Field(default="", description="One line for the gallery card; default the description")
    chips: list[str] = Field(default_factory=list, description="Short words on the card header, in pipeline order")
    source: str | None = Field(default=None, description="The data the pipeline starts from, shown before the steps")
    provide: str | None = Field(default=None, description="What the user gives, in a sentence")
    estimate: str | None = Field(default=None, description="Rough time and memory of a run")
