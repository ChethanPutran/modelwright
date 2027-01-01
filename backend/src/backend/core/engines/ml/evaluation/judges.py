"""A language model as judge of another model's answers. Plugins add judges (D27 §5, kind ``evaluator``); the
Language-model tuning plugin brings the one built so far.

``judge_score`` is the mean of the judge's 0 to 1 rating of each answer against the criteria; where every row has a
reference answer, ``judge_win_rate`` is the mean chance that the judge picks the answer over the reference. Both are the
opinion of one model: compare runs scored by the same judge and criteria only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from backend.core.engines.ml.registry import Registry


class JudgeError(ValueError):
    """The answers cannot be judged."""


class AnswerJudge(Protocol):
    def rate(self, prompts: Sequence[str], answers: Sequence[str]) -> list[float]: ...

    def compare(self, prompts: Sequence[str], first: Sequence[str], second: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class JudgeSpec:
    """``create(model, criteria)`` loads the model that judges (a Hub name or a folder)."""

    id: str
    label: str
    create: Callable[[str, str], AnswerJudge]


JUDGES: Registry[JudgeSpec] = Registry("judge")


@dataclass(frozen=True)
class Judging:
    """The judge a run asked for."""

    model: str
    criteria: str

    def score(
        self, prompts: Sequence[str], answers: Sequence[str], references: Sequence[str] | None = None
    ) -> tuple[dict[str, float], list[float]]:
        """The judge metrics, and the rating of each answer."""
        spec = next((JUDGES.get(name) for name in JUDGES), None)
        if spec is None:
            raise JudgeError("A judge model needs the Language-model tuning plugin")
        if not prompts:
            raise JudgeError("There are no answers to judge")
        try:
            judge = spec.create(self.model, self.criteria)
            ratings = judge.rate(prompts, answers)
            metrics = {"judge_score": sum(ratings) / len(ratings)}
            if references is not None:
                wins = judge.compare(prompts, answers, references)
                metrics["judge_win_rate"] = sum(wins) / len(wins)
        except (OSError, RuntimeError, ValueError) as exc:  # no such model, or a tokenizer without the reply words
            raise JudgeError(f"The judge model {self.model!r} could not judge the answers: {exc}") from exc
        return metrics, ratings
