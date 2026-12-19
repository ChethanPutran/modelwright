"""Evaluation stage config: the single source of its defaults and limits."""

from typing import Any

from pydantic import BaseModel, Field


class EvaluationConfig(BaseModel):
    """Model evaluation configuration model"""
    metrics: list[str] = Field(default_factory=lambda: ["accuracy"], description="List of evaluation metrics to compute")
    additional_params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters for model evaluation")
    model_path: str = Field(default="")
    dataset_path: str = Field(default="")
    predictions: list[dict[str, Any]] | None = None
    evaluation_results: dict[str, Any] = Field(default_factory=dict)
