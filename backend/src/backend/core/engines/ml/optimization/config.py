"""Optimization stage config: the single source of its defaults and limits."""

from typing import Any

from pydantic import Field

from backend.core.engines.ml.hub import HubTokenMixin


class OptimizationConfig(HubTokenMixin):
    """Model optimization configuration model"""
    optimization_type: str = Field(default="quantization", description="Type of optimization (quantization, pruning, distillation)")
    additional_params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters for model optimization")
    metrics: dict[str, Any] = Field(default_factory=dict)
    original_size: int | None = Field(default=None)
    optimized_size: int | None = Field(default=None)
    compression_ratio: float | None = Field(default=None)
    input_model_path: str = Field(default="")
    target_sparsity: float = Field(default=0.5, ge=0, le=0.95, description="Fraction of weights to prune (pruning)")
    dataset_path: str = Field(default="", description="Optional data to compare perplexity before/after")
    output_model_path: str | None = Field(default=None)
