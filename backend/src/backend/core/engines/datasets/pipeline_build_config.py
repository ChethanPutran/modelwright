"""Config of a data-pipeline build job: one saved revision of a data pipeline, in its project (stage config)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DataPipelineBuildConfig(BaseModel):
    """What a build job runs: one saved revision of a data pipeline, in its project."""

    pipeline_id: str = Field(default="", description="the data pipeline (pipeline_definitions.id, kind 'data')")
    pipeline_name: str = Field(default="")
    revision: int = Field(default=0, ge=0)
    project_id: str = Field(default="")
    document: dict[str, Any] = Field(default_factory=dict, description="the document at that revision")
    generators: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="the generators its generator steps name, looked up when the build started"
    )
    results: dict[str, Any] | None = Field(default=None, description="set when the build finished")
