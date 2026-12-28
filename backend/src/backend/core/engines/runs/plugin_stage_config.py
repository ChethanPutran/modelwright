"""The job config of a step of a plugin's stage (D27 §5): which stage, its settings and which of them take upstream
artifacts. The settings stay a plain dict here; the stage's own config model checks them when the job is built and
again when it runs, so a job can travel to a pipeline worker without the plugin's classes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PluginStageInput(BaseModel):
    field: str = Field(description="settings field that takes the artifact")
    kind: str = Field(description="artifact kind: data, model, tokenizer, ...")
    required: bool = True


class PluginStageConfig(BaseModel):
    stage: str = Field(description="id of the plugin's stage")
    settings: dict[str, Any] = Field(default_factory=dict, description="the step's settings, as the stage's config")
    inputs: list[PluginStageInput] = Field(default_factory=list, description="settings fields wired from upstream")
