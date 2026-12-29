"""Means, intervals and paired differences of an experiment, against SciPy and hand-made cases."""

from __future__ import annotations

import pytest
from scipy import stats as scipy_stats

from backend.core.features.experiments import stats

PAPER = {1: 0.871, 2: 0.866, 3: 0.875, 4: 0.869, 5: 0.872}
WIDER = {1: 0.883, 2: 0.874, 3: 0.885, 4: 0.884, 5: 0.880}


def test_an_arms_interval_is_the_t_interval_of_the_mean() -> None:
    values = list(PAPER.values())
    found = stats.summarize(values)
    low, high = scipy_stats.t.interval(0.95, 4, loc=found["mean"], scale=scipy_stats.sem(values))
    assert (found["n"], found["ci_low"], found["ci_high"]) == (5, pytest.approx(low), pytest.approx(high))
    assert stats.summarize([0.5]) == {"n": 1, "mean": 0.5, "std": None, "ci_low": None, "ci_high": None}


def test_five_seeds_are_compared_with_a_paired_t_test() -> None:
    found = stats.compare(WIDER, PAPER)
    expected = scipy_stats.ttest_rel(list(WIDER.values()), list(PAPER.values()))
    interval = expected.confidence_interval()
    assert found is not None
    assert found["method"] == "paired_t" and found["significant"] is True
    assert found["p_value"] == pytest.approx(expected.pvalue)
    assert (found["ci_low"], found["ci_high"]) == (pytest.approx(interval.low), pytest.approx(interval.high))
    assert found["differences"][0] == {"seed": 1, "difference": 0.012}  # no floating-point dust


def test_a_difference_whose_interval_holds_0_is_not_significant() -> None:
    found = stats.compare({**PAPER, 1: 0.880, 2: 0.860}, PAPER)
    assert found is not None and found["ci_low"] < 0 < found["ci_high"]
    assert found["significant"] is False


def test_fewer_than_five_seeds_never_claim_a_difference() -> None:
    found = stats.compare({s: WIDER[s] for s in (1, 2, 3, 4)}, PAPER)
    assert found is not None and found["method"] == "bootstrap"
    assert 0.008 <= found["ci_low"] <= found["mean_difference"] <= found["ci_high"] <= 0.015
    assert found["p_value"] == pytest.approx(2 / 16)  # all signs agree: two of the 2^4 assignments are as extreme
    assert found["significant"] is False


def test_only_the_seeds_both_completed_are_paired() -> None:
    found = stats.compare({1: 0.5, 9: 0.9}, {1: 0.4, 2: 0.3})
    assert found is not None and [d["seed"] for d in found["differences"]] == [1]
    assert found["mean_difference"] == 0.1 and found["method"] is None and found["significant"] is None
    assert stats.compare({1: 0.5}, {2: 0.5}) is None


@pytest.mark.parametrize(("shift", "p_value", "significant"), [(0.0, 1.0, False), (0.5, 0.0, True)])
def test_the_same_change_on_every_seed_has_no_spread(shift: float, p_value: float, significant: bool) -> None:
    found = stats.compare({s: s + shift for s in range(5)}, {s: float(s) for s in range(5)})
    assert found is not None and (found["p_value"], found["significant"]) == (p_value, significant)
