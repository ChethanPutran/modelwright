"""Request and response models of the saved-comparison routes (d21 "Compare")."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Self

from pydantic import Field, model_validator

from backend.api.schemas.base import Contract
from backend.api.schemas.common import ActorRef


class SavedComparison(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "cmp_0a1b2c3d4e5f",
        "name": "Learning rate sweep",
        "kind": "train",
        "run_ids": ["5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11", "7c2f1d0b-4a2f-4d66-8b62-1a7d3b2e8f22"],
        "experiment_id": None,
        "created_at": "2026-12-24T10:00:00Z",
        "created_by": {"user_id": "u_chethan04", "name": "Chethan", "initials": "CH"},
    }
    id: str
    name: str
    kind: str = Field(description="the run kind compared: train, evaluate, ... (GET /pipelines/stages compare.kind)")
    run_ids: list[str] = Field(description="empty for a saved experiment")
    experiment_id: str | None = Field(None, description="the experiment it holds instead of runs (GET /experiments/{id})")
    created_at: datetime
    created_by: ActorRef | None = Field(None, description="null when authentication is off")


class SavedComparisonCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "Learning rate sweep",
        "run_ids": ["5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11", "7c2f1d0b-4a2f-4d66-8b62-1a7d3b2e8f22"],
    }
    name: str = Field(min_length=1, max_length=120)
    run_ids: list[str] | None = Field(None, min_length=2, max_length=5, description="runs of the project, all of one kind")
    experiment_id: str | None = Field(None, description="an experiment of the project, instead of run_ids")

    @model_validator(mode="after")
    def _runs_or_an_experiment(self) -> Self:
        if (self.run_ids is None) == (self.experiment_id is None):
            raise ValueError("A comparison holds either run_ids or an experiment_id")
        return self
