"""The experiment contract Doc Explainer builds on (d21 "Experiments"): what a request may hold, and a true example."""

from __future__ import annotations

import copy
import statistics
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.api.schemas.experiments import Experiment, ExperimentCreate
from backend.main import app


def _request(**changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(ExperimentCreate.EXAMPLE), **changes}


def _same_label(request: dict[str, Any]) -> None:
    request["arms"][1]["label"] = "Paper"


def _same_seed(request: dict[str, Any]) -> None:
    request["seeds"] = [1, 1]


def _unknown_baseline(request: dict[str, Any]) -> None:
    request["baseline"] = "Someone else"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_same_label, "Two arms have the same label"),
        (_same_seed, "A seed is listed twice"),
        (_unknown_baseline, "is not the label of an arm"),
    ],
)
def test_a_request_that_cannot_be_compared_is_refused_with_the_reason(
    change: Callable[[dict[str, Any]], None], message: str
) -> None:
    request = _request()
    change(request)
    with pytest.raises(ValidationError, match=message):
        ExperimentCreate.model_validate(request)
    response = TestClient(app).post("/api/v1/experiments", json=request)
    assert response.status_code == 422 and message in response.text


def test_the_fields_doc_explainer_sends_are_enough() -> None:
    request = _request()
    del request["baseline"]
    assert ExperimentCreate.model_validate(request).baseline is None


def test_the_example_result_follows_from_its_runs() -> None:
    example = Experiment.model_validate(Experiment.EXAMPLE)
    values = {arm.label: [r.metrics["accuracy"] for r in example.runs if r.arm == arm.label] for arm in example.arms}
    for arm in example.arms:
        summary = arm.metrics["accuracy"]
        assert summary.n == len(values[arm.label])
        assert summary.mean == pytest.approx(statistics.mean(values[arm.label]), abs=1e-4)
        assert summary.std == pytest.approx(statistics.stdev(values[arm.label]), abs=1e-4)
    [comparison] = example.comparisons
    expected = [b - a for a, b in zip(values["Paper"], values["Wider"], strict=True)]
    assert [d.difference for d in comparison.differences] == pytest.approx(expected)
    assert comparison.mean_difference == pytest.approx(statistics.mean(expected))
