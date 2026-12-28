"""Evaluators that plugins add (D27 §5, kind ``evaluator``): metrics and a report for a kind of model the built-in
evaluations do not know (a policy rolled out in an environment, a physics model checked against its equations).

The Evaluation step asks each registered evaluator, in order, whether it takes the model; the first that does runs in
place of the built-in evaluations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from backend.core.engines.ml.registry import Registry


class EvaluatorResultError(ValueError):
    """An evaluator's result lacks its metrics."""


@dataclass(frozen=True)
class Evaluator:
    """``accepts(model_path)`` says whether it evaluates this model (without loading it if it can);
    ``evaluate(model_path, dataset_path, report, may_read)`` returns ``{"metrics": {...}}`` and may add a
    ``"summary"`` line and anything else the report should keep."""

    id: str
    label: str
    accepts: Callable[[str], bool]
    evaluate: Callable[[str, str, Callable[[float, str], None], Callable[[str], bool]], dict[str, Any]]


EVALUATORS: Registry[Evaluator] = Registry("evaluator")


def evaluator_for(model_path: str) -> Evaluator | None:
    """The first registered evaluator that takes this model, or None for the built-in evaluations."""
    for name in EVALUATORS:
        evaluator = EVALUATORS.get(name)
        if evaluator.accepts(model_path):
            return evaluator
    return None


def run_evaluator(
    evaluator: Evaluator,
    model_path: str,
    dataset_path: str,
    report: Callable[[float, str], None],
    may_read: Callable[[str], bool],
) -> dict[str, Any]:
    result = dict(evaluator.evaluate(model_path, dataset_path, report, may_read))
    if not isinstance(result.get("metrics"), dict):
        raise EvaluatorResultError(f"The {evaluator.label} evaluator returned no metrics")
    result.setdefault("evaluator", evaluator.id)
    return result
