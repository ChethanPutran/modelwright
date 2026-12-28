"""Optimization methods that plugins add (D27 §5, kind ``optimization``).

The built-in methods (``optimize.SUPPORTED``) stay where they are; a plugin's method is listed after them in the
Optimization step's form and run in their place when a step chooses it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.registry import Registry

# What the Optimization step shows and stores; a method returns at least these metrics.
REQUIRED_METRICS = ("size_before_mb", "size_after_mb", "speedup", "compression_ratio")


class OptimizationResultError(ValueError):
    """A method's result lacks what the Optimization step records."""


@dataclass(frozen=True)
class OptimizationMethod:
    """``run(input_model_path, output_dir, target_sparsity, dataset_path, report)`` writes the optimized model under
    ``output_dir`` and returns ``{"model_path", "metrics": {REQUIRED_METRICS...}}``."""

    id: str
    label: str
    run: Callable[[str, Path, float, str | None, Callable[[float, str], None]], dict[str, Any]]
    # Whether it optimizes the model at this path (a graph model, a language model, a model its plugin made...).
    accepts: Callable[[str], bool] = field(default=lambda model_path: True)


OPTIMIZATIONS: Registry[OptimizationMethod] = Registry("optimization")


def run_method(
    method: OptimizationMethod,
    input_model_path: str,
    output_dir: Path,
    target_sparsity: float,
    dataset_path: str | None,
    report: Callable[[float, str], None],
) -> dict[str, Any]:
    """Run a plugin's method on a model it supports and check that its result says what the step records."""
    if not method.accepts(input_model_path):
        raise ValueError(f"The {method.label} optimization does not apply to the model {input_model_path}")
    result = dict(method.run(input_model_path, output_dir, target_sparsity, dataset_path, report))
    missing = [m for m in REQUIRED_METRICS if m not in result.get("metrics", {})]
    if "model_path" not in result or missing:
        raise OptimizationResultError(
            f"The {method.label} optimization returned no {'model_path' if 'model_path' not in result else ''}"
            f"{' metrics ' + ', '.join(missing) if missing else ''}".strip()
        )
    result.setdefault("optimization_type", method.id)
    return result
