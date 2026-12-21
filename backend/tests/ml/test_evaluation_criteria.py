"""Pass criteria of the Evaluation step and the classification scores they read (macro / weighted F1, precision, recall)."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from backend.core.engines.ml.evaluation.config import EvaluationConfig
from backend.core.engines.ml.evaluation.criteria import CriteriaError, check_criteria, describe_failures, parse_criteria
from backend.core.engines.ml.tasks.metrics import classification_scores


def test_criteria_are_read_with_any_separator() -> None:
    assert parse_criteria("accuracy >= 0.9, macro_f1>0.8;\nloss <= 1e-1") == [
        ("accuracy", ">=", 0.9),
        ("macro_f1", ">", 0.8),
        ("loss", "<=", 0.1),
    ]
    assert parse_criteria("") == [] and parse_criteria(" , ") == []


@pytest.mark.parametrize("bad", ["accuracy", "accuracy >= high", ">= 0.9", "accuracy => 0.9"])
def test_unreadable_criteria_are_refused_with_the_bad_part(bad: str) -> None:
    with pytest.raises(CriteriaError, match="Cannot read the criterion"):
        parse_criteria(f"loss <= 1, {bad}")
    with pytest.raises(ValidationError, match="Cannot read the criterion"):
        EvaluationConfig(criteria=bad)


def test_criteria_pass_fail_and_a_missing_metric_fails() -> None:
    rows = check_criteria("accuracy >= 0.9, macro_f1 >= 0.95, r2 > 0", {"accuracy": 0.93, "macro_f1": 0.91})
    assert [(r["metric"], r["value"], r["passed"]) for r in rows] == [
        ("accuracy", 0.93, True),
        ("macro_f1", 0.91, False),
        ("r2", None, False),
    ]
    why = describe_failures(rows, ["accuracy", "macro_f1"])
    assert (
        "macro_f1 is 0.91, wanted >= 0.95" in why
        and "r2 was not computed (this evaluation has: accuracy, macro_f1)" in why
    )


def test_classification_scores_match_scikit_learn() -> None:
    y = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 1])
    pred = torch.tensor([0, 1, 0, 1, 2, 2, 2, 0, 2, 1])
    scores, per_class, confusion = classification_scores(pred, y, ["a", "b", "c"])
    expect = {
        "accuracy": accuracy_score(y, pred),
        "macro_precision": precision_score(y, pred, average="macro"),
        "macro_recall": recall_score(y, pred, average="macro"),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
    }
    assert scores == pytest.approx(expect)
    assert per_class["c"]["support"] == 4 and int(confusion.sum()) == len(y)
