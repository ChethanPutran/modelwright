"""Request and response models of the sample projects (d21 "Onboarding", ISS-0107)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.pipelines import ProjectLastRun


class ProjectStats(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "runs": 7,
        "artifacts": 18,
        "modified_at": "2026-12-17T16:40:00Z",
        "last_run": {
            "execution_id": "0b2c...",
            "run_number": 7,
            "status": "completed",
            "current_step": None,
            "progress": None,
            "failed_step": None,
        },
    }
    runs: int = Field(description="number of runs in the project")
    artifacts: int = Field(description="number of recorded run outputs")
    modified_at: datetime = Field(description="last change to anything in the project")
    last_run: ProjectLastRun | None = Field(None)


class ProjectSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "p_3f9a1c2b7d10",
        "name": "Vision experiments",
        "description": "Retina grading",
        "created_at": "2026-12-03T09:14:00Z",
        "role": "admin",
        "is_default": False,
        "stats": {
            "runs": 12,
            "artifacts": 31,
            "modified_at": "2026-12-18T10:12:00Z",
            "last_run": {
                "execution_id": "6c1e5c1e-2b4f-4c55-9a7a-1f0e2d3c4b5a",
                "run_number": 12,
                "status": "running",
                "current_step": "Fine-tune",
                "progress": 0.64,
                "failed_step": None,
            },
        },
    }
    id: str = Field(description="project id ('default' for the shared project)")
    name: str
    description: str | None = Field(None)
    created_at: datetime
    role: Literal["viewer", "developer", "maintainer", "admin"] = Field(
        description="caller's role in the project (values as core/tenancy/identity Role)"
    )
    is_default: bool = Field(description="the shared default project (cannot be renamed or deleted)")
    stats: ProjectStats | None = Field(None, description="only with include=stats")


class SampleProject(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "retina_grading",
        "title": "Retina grading",
        "modality": "vision",
        "modality_label": "Images",
        "description": "Grade diabetic retinopathy from fundus photos with a fine-tuned ResNet.",
        "data_summary": "8,412 images",
        "estimate": "~25 min on GPU",
        "pipeline_template_id": "image_classifier",
        "available": True,
        "unavailable_reason": None,
    }
    id: str
    title: str
    modality: str
    modality_label: str
    description: str
    data_summary: str = Field(description="e.g. '8,412 images'")
    estimate: str = Field(description="e.g. '~25 min on GPU'")
    pipeline_template_id: str
    available: bool
    unavailable_reason: str | None = Field(None)


class SampleProjectCreated(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "project": {
            "id": "p_77ab",
            "name": "Retina grading (sample)",
            "description": "Sample project",
            "created_at": "2026-12-18T10:30:00Z",
            "role": "admin",
            "is_default": False,
            "stats": None,
        },
        "pipeline_id": "pl_9e01",
        "job_id": "job_4f2c",
    }
    project: ProjectSummary
    pipeline_id: str
    job_id: str | None = Field(None, description="data fetch job")


ProjectStats.model_rebuild()
ProjectSummary.model_rebuild()
SampleProject.model_rebuild()
SampleProjectCreated.model_rebuild()

# The sample projects as the Onboarding design shows them.
SAMPLE_PROJECTS_EXAMPLE: list[dict[str, Any]] = [
    SampleProject.EXAMPLE,
    {
        "id": "house_prices",
        "title": "House prices",
        "modality": "tabular",
        "modality_label": "Tabular",
        "description": "Predict sale price from 79 columns with an MLP regressor.",
        "data_summary": "1,460 rows",
        "estimate": "~2 min on CPU",
        "pipeline_template_id": "tabular_classifier",
        "available": True,
        "unavailable_reason": None,
    },
    {
        "id": "tiny_shakespeare",
        "title": "Tiny Shakespeare",
        "modality": "text",
        "modality_label": "Text",
        "description": "Train a small language model and tokenizer from scratch.",
        "data_summary": "1.1 MB text",
        "estimate": "~12 min on GPU",
        "pipeline_template_id": "language_model_from_scratch",
        "available": True,
        "unavailable_reason": None,
    },
]
