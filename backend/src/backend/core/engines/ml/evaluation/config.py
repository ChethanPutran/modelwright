"""Evaluation stage config: the single source of its defaults and limits."""

from typing import Any

from pydantic import Field, field_validator

from backend.core.engines.ml.evaluation.criteria import parse_criteria
from backend.core.engines.ml.hub import HubTokenMixin


class EvaluationConfig(HubTokenMixin):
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
    prompts: str = Field(
        default="",
        description="Language models: prompts to generate sample text from, one per line "
        "(empty = the first words of the first and last evaluation texts)",
    )
    max_length: int = Field(
        default=128, ge=8, le=8192, description="Language models: tokens per evaluation sequence (longer texts are cut)"
    )
    batch_size: int = Field(default=8, ge=1, le=1024, description="Language and vision-language models: sequences or images scored together")
    max_batches: int = Field(
        default=50, ge=1, le=100_000, description="Language and vision-language models: the most evaluation batches scored (images, for a vision-language model)"
    )

    score_predictions: bool = Field(
        default=False,
        description="Score a file of predictions and references (JSON lines) instead of a model: text, class scores, "
        "ranked items, boxes or masks. A folder with generated/ and reference/ pictures is scored by FID",
    )
    ranking_k: int = Field(
        default=10, ge=1, le=1000, description="Ranking predictions: how many of the top items NDCG, recall and precision look at"
    )

    judge_model: str = Field(
        default="",
        description="A language model that judges the answers (Hugging Face name or folder; empty = none). For a "
        "language model it judges the answers to your sample prompts; for a predictions file, rows need a prompt",
    )
    judge_criteria: str = Field(
        default="helpful, correct and harmless", min_length=1, max_length=500, description="What the judge looks for"
    )

    benchmark: str = Field(
        default="",
        description="Run a standard benchmark on a language model instead of scoring a dataset (empty = none)",
    )
    benchmark_limit: int = Field(
        default=100, ge=0, le=1_000_000,
        description="Benchmark: the first this many questions (0 = all; only a full run compares with published scores)",
    )

    def prompt_list(self) -> list[str] | None:
        """The prompts, one per non-empty line; None when there are none."""
        return [line.strip() for line in self.prompts.splitlines() if line.strip()] or None

    @field_validator("criteria")
    @classmethod
    def _readable_criteria(cls, value: str) -> str:
        parse_criteria(value)  # CriteriaError is a ValueError: the step's settings are refused with its message
        return value
