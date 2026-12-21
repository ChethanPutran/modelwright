"""Evaluation stage config: the single source of its defaults and limits."""

from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.core.engines.ml.evaluation.criteria import parse_criteria


class EvaluationConfig(BaseModel):
    """Model evaluation configuration model"""
    metrics: list[str] = Field(default_factory=lambda: ["accuracy"], description="List of evaluation metrics to compute")
    additional_params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters for model evaluation")
    model_path: str = Field(default="")
    dataset_path: str = Field(default="")
    predictions: list[dict[str, Any]] | None = None
    evaluation_results: dict[str, Any] = Field(default_factory=dict)
    criteria: str = Field(
        default="",
        description="Pass criteria, e.g. accuracy >= 0.9, macro_f1 >= 0.85 (comma separated; empty = none). "
        "The result records criteria_passed, which a later step's run_if can read",
    )
    fail_on_criteria: bool = Field(default=True, description="Fail the step when a criterion is not met")

    @field_validator("criteria")
    @classmethod
    def _readable_criteria(cls, value: str) -> str:
        parse_criteria(value)  # CriteriaError is a ValueError: the step's settings are refused with its message
        return value
