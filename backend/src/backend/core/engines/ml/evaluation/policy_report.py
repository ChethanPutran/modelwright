"""The evaluation report of a policy (reinforcement learning, robots): how well it does under each condition it was
played in. Plugin stages that evaluate policies write it, and the Evaluation screen lists it beside the reports of
other models (``core/features/evaluation/reports.py``).

``slices`` holds one row per condition, in the shape of the slices of the other reports; ``metrics`` is their mean,
each condition counting the same.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TASK = "policy"
REPORT_KIND = "report"  # the artifact kind a stage gives the report's file
METRIC_LABELS = {"success_rate": "Success rate", "mean_return": "Average return", "mean_length": "Episode length"}
HIGHER_IS_BETTER = {"success_rate", "mean_return"}
METRIC_DECIMALS = {"mean_length": 1}


@dataclass(frozen=True)
class Condition:
    """The episodes played under one condition ("Variation 0.5", "Changed light")."""

    name: str
    returns: Sequence[float]
    lengths: Sequence[int]
    successes: Sequence[bool]

    def metrics(self) -> dict[str, float]:
        return {
            "success_rate": round(float(np.mean(self.successes)), 6),
            "mean_return": round(float(np.mean(self.returns)), 6),
            "mean_length": round(float(np.mean(self.lengths)), 3),
        }


def write_policy_report(
    path: Path, policy_path: str, environment: str, conditions: Sequence[Condition], details: dict[str, Any]
) -> dict[str, float]:
    """Write the report to ``path`` and return its overall metrics. ``environment`` is its display name; ``details``
    is what the stage keeps besides (its algorithm, seeds, results in its own words)."""
    if not conditions or any(not len(c.returns) == len(c.lengths) == len(c.successes) > 0 for c in conditions):
        raise ValueError("a policy report needs conditions with a return, a length and an outcome per episode")
    rows = [(c, c.metrics()) for c in conditions]
    overall = {key: round(float(np.mean([m[key] for _, m in rows])), 6) for key in METRIC_LABELS}
    report = {
        **details,
        "task": TASK,
        "model_path": policy_path,
        "environment_label": environment,
        "metrics": {**overall, "evaluated_samples": sum(len(c.returns) for c in conditions)},
        "slices": [
            {
                "name": c.name,
                "samples": len(c.returns),
                "metrics": m,
                "delta_vs_overall": {key: round(m[key] - overall[key], 6) for key in m},
            }
            for c, m in rows
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return overall
