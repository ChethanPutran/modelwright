"""A training target: stop once an evaluation metric reaches a threshold (D22 §4.6).

Pure helpers shared by the trainers and the stage config; they import nothing from the engine.
"""

from __future__ import annotations

from typing import Literal

TargetOp = Literal["<=", ">="]
LM_METRICS = ("eval_loss", "eval_perplexity")
GRAPH_METRICS = ("val_loss", "val_accuracy")  # per epoch, on the validation split (classification has accuracy)


def target_met(metrics: dict[str, float], metric: str, op: str, value: float) -> bool:
    """True when ``metrics[metric]`` is on the right side of ``value``; False when unset or the metric is missing."""
    if not metric:
        return False
    got = metrics.get(metric)
    if got is None:
        return False
    return got <= value if op == "<=" else got >= value


def stop_reason(*, stopped: bool, target_hit: bool, early_stopped: bool, has_target: bool) -> str:
    """Why a run ended: ``stopped`` (by the user), ``target_met``, ``early_stopping``, ``budget_exhausted`` (a target
    was set and never reached) or ``completed``."""
    if stopped:
        return "stopped"
    if target_hit:
        return "target_met"
    if early_stopped:
        return "early_stopping"
    return "budget_exhausted" if has_target else "completed"
