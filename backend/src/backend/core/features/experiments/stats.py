"""Means, intervals and paired differences over the seeds of an experiment.

- **An arm:** mean, sample standard deviation and the 95 % t interval of the mean over its completed seeds.
- **An arm against the baseline:** the differences of the seeds both completed. From ``MIN_T_SEEDS`` seeds on, a paired
  t-test. Below that the t-test leans on a normality nobody can check, so the interval is a percentile bootstrap (every
  resample is enumerated, so the answer never varies) and the p-value the exact sign-flip test.

A difference is significant when the interval leaves out 0 and p < 0.05. For the t-test the two are the same thing. With
fewer than ``MIN_T_SEEDS`` seeds the sign-flip test cannot go below 0.125, so nothing is called significant: the
bootstrap interval alone would leave out 0 whenever the seeds agree in sign, which two seeds do half the time by chance.
"""

from __future__ import annotations

import itertools
import math
import statistics
from typing import Any

ALPHA = 0.05
MIN_T_SEEDS = 5
_DIGITS = 10  # drops the floating-point dust of a subtraction


def _t_half_width(values: list[float]) -> float:
    from scipy.stats import t

    spread = statistics.stdev(values) / math.sqrt(len(values))
    return float(t.ppf(1 - ALPHA / 2, len(values) - 1)) * spread


def summarize(values: list[float]) -> dict[str, Any]:
    """``MetricSummary`` of one metric over an arm's completed seeds."""
    mean = statistics.fmean(values)
    if len(values) == 1:
        return {"n": 1, "mean": mean, "std": None, "ci_low": None, "ci_high": None}
    half = _t_half_width(values)
    return {
        "n": len(values),
        "mean": mean,
        "std": statistics.stdev(values),
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


def _paired_t(differences: list[float]) -> tuple[float, float, float]:
    from scipy.stats import t

    n, mean = len(differences), statistics.fmean(differences)
    error = statistics.stdev(differences) / math.sqrt(n)
    if error == 0:  # every seed moved by the same amount
        return mean, mean, 0.0 if mean else 1.0
    half = _t_half_width(differences)
    return mean - half, mean + half, float(2 * t.sf(abs(mean / error), n - 1))


def _bootstrap(differences: list[float]) -> tuple[float, float, float]:
    import numpy as np

    n = len(differences)
    means = [statistics.fmean(sample) for sample in itertools.product(differences, repeat=n)]
    low, high = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
    observed = abs(sum(differences))
    flips = [
        abs(sum(s * d for s, d in zip(signs, differences, strict=True)))
        for signs in itertools.product((1, -1), repeat=n)
    ]
    p_value = sum(1 for f in flips if f >= observed - 10**-_DIGITS) / len(flips)
    return float(low), float(high), p_value


def compare(arm: dict[int, float], baseline: dict[int, float]) -> dict[str, Any] | None:
    """The paired part of ``ArmComparison`` (arm minus baseline) from ``{seed: value}``; None without a shared seed."""
    shared = [seed for seed in arm if seed in baseline]
    if not shared:
        return None
    differences = [round(arm[seed] - baseline[seed], _DIGITS) for seed in shared]
    out: dict[str, Any] = {
        "differences": [{"seed": s, "difference": d} for s, d in zip(shared, differences, strict=True)],
        "mean_difference": round(statistics.fmean(differences), _DIGITS),
        "ci_low": None,
        "ci_high": None,
        "p_value": None,
        "method": None,
        "significant": None,
    }
    if len(shared) == 1:
        return out
    paired_t = len(shared) >= MIN_T_SEEDS
    low, high, p_value = _paired_t(differences) if paired_t else _bootstrap(differences)
    return {
        **out,
        "ci_low": low,
        "ci_high": high,
        "p_value": p_value,
        "method": "paired_t" if paired_t else "bootstrap",
        "significant": not low <= 0 <= high and p_value < ALPHA,
    }
