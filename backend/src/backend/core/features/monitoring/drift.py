"""Drift of a deployment: prediction drift and input drift, each against a reference.

- **Prediction drift**: the population stability index (PSI) of the predicted-class shares against the class
  distribution (per-class ``support``) of the newest evaluation report of the deployed model, that is the labelled
  data the model was checked on. Without such a report it is not measured; the Monitoring screen says so.
- **Input drift** (ISS-0167): graph model servers count their inputs in fixed bins per feature (tabular columns;
  brightness, contrast, width and height of images) and keep their most recent input vectors
  (``core/engines/ml/runtime/input_stats.py``). The reference is ``input_reference.json``, written into the model
  folder at training time. Each feature gets a PSI of the last hour's bin counts against the training counts; the
  recent vectors get a maximum mean discrepancy (MMD, input ``MMD_INPUT``) against the reference sample. The hour of
  bin counts lives in the collector's memory (``InputWindow``), so after an API restart the first input PSI waits for
  ``MIN_INPUTS`` new inputs; the scores themselves are stored like the prediction PSI.

Language models and models trained before the reference existed have no input reference: no input drift.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np

from backend.core.engines.ml.runtime import input_stats
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.monitoring import histogram
from backend.core.features.monitoring.store import MonitoringStore

logger = logging.getLogger(__name__)

DRIFT_INPUT = "predicted class"
DRIFT_MEASURE = "psi"
WINDOW_MINUTES = 60  # predictions compared with the reference
EVERY_MINUTES = 10  # how often a deployment's drift is measured
MIN_PREDICTIONS = 50  # fewer predictions in the window give too noisy a PSI
PSI_WARNING = 0.1  # the usual reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift
PSI_CRITICAL = 0.25
MMD_MEASURE = "mmd"
MMD_INPUT = "input vectors"
MIN_INPUTS = 50  # inputs of a feature in the window before its PSI is measured
MIN_MMD_SAMPLE = 30  # recent input vectors (and reference vectors) before the MMD is measured
MMD_WARNING = 0.05  # squared MMD with the median-distance RBF kernel (input_stats.mmd)
MMD_CRITICAL = 0.15
MAX_INPUT_NAME = 128  # drift_scores.input column

Status = Literal["good", "warning", "critical"]


def status_of(score: float, warning: float = PSI_WARNING, critical: float = PSI_CRITICAL) -> Status:
    """good / warning / critical for a PSI value (or another score with its own limits)."""
    if score >= critical:
        return "critical"
    if score >= warning:
        return "warning"
    return "good"


class InputWindow:
    """The last ``WINDOW_MINUTES`` of one deployment's input bin counts, and its replicas' latest input vectors."""

    def __init__(self) -> None:
        self.minutes: dict[datetime, dict[str, list[int]]] = {}
        self.samples: dict[str, list[list[float]]] = {}

    def add(self, minute: datetime, increments: dict[str, list[int]]) -> None:
        bucket = self.minutes.setdefault(minute, {})
        for name, counts in increments.items():
            total = bucket.setdefault(name, [0] * len(counts))
            if len(total) == len(counts):
                bucket[name] = [a + b for a, b in zip(total, counts, strict=True)]

    def set_sample(self, container: str, sample: list[list[float]]) -> None:
        self.samples[container] = sample

    def keep_containers(self, names: set[str]) -> None:
        for name in set(self.samples) - names:
            del self.samples[name]

    def histogram(self, since: datetime) -> dict[str, list[int]]:
        """Bin counts per feature since ``since`` (older minutes are dropped)."""
        for minute in [m for m in self.minutes if m < since]:
            del self.minutes[minute]
        total: dict[str, list[int]] = {}
        for bucket in self.minutes.values():
            for name, counts in bucket.items():
                current = total.setdefault(name, [0] * len(counts))
                if len(current) == len(counts):
                    total[name] = [a + b for a, b in zip(current, counts, strict=True)]
        return total

    def sample(self) -> list[list[float]]:
        """The replicas' recent input vectors together (at most ``input_stats.SAMPLE_SIZE``)."""
        pooled = [row for rows in self.samples.values() for row in rows]
        return pooled[-input_stats.SAMPLE_SIZE :]


def input_reference(model_uri: str) -> dict[str, Any] | None:
    """The model's training input reference (``input_reference.json``), or None (blocking; call it in a thread)."""
    return input_stats.read_reference(model_uri) if model_uri else None


async def measure_inputs(
    store: MonitoringStore, deployment_id: str, ref: dict[str, Any], window: InputWindow, now: datetime
) -> list[dict[str, Any]]:
    """PSI per input feature and the MMD of the recent input vectors against ``ref``; stores and returns the scores
    measured (features with too few inputs are skipped)."""
    measured: list[dict[str, Any]] = []
    for name, counts in window.histogram(now - timedelta(minutes=WINDOW_MINUTES)).items():
        reference_counts = (ref.get("counts") or {}).get(name)
        if not reference_counts or len(reference_counts) != len(counts) or sum(counts) < MIN_INPUTS:
            continue
        score = histogram.psi(
            {str(i): float(n) for i, n in enumerate(reference_counts)}, {str(i): float(n) for i, n in enumerate(counts)}
        )
        measured.append({"input": name[:MAX_INPUT_NAME], "measure": DRIFT_MEASURE, "score": score})
    sample, reference_sample = window.sample(), ref.get("sample") or []
    if len(sample) >= MIN_MMD_SAMPLE and len(reference_sample) >= MIN_MMD_SAMPLE:
        try:
            score = round(input_stats.mmd(np.asarray(sample), np.asarray(reference_sample)), 4)
        except ValueError as exc:  # vectors of another length: the model was replaced under the deployment
            logger.warning("No input MMD for deployment %s: %s", deployment_id, exc)
        else:
            measured.append({"input": MMD_INPUT, "measure": MMD_MEASURE, "score": score})
    for row in measured:
        limits = (MMD_WARNING, MMD_CRITICAL) if row["measure"] == MMD_MEASURE else (PSI_WARNING, PSI_CRITICAL)
        row.update({"status": status_of(row["score"], *limits), "at": now})
        await store.add_drift(deployment_id, row["input"], row["measure"], row["score"], row["status"], now)
    return measured


async def reference(reports: EvaluationReports, project_id: str, model_uri: str) -> dict[str, Any] | None:
    """``{"report_id", "counts"}`` from the newest evaluation report of the model with per-class support, or None."""
    if not model_uri:
        return None
    found = await reports.latest_for_model(project_id, model_uri)
    if found is None:
        return None
    summary, report = found
    counts = {
        str(name): float(row.get("support") or 0)
        for name, row in (report.get("per_class") or {}).items()
        if isinstance(row, dict)
    }
    if not sum(counts.values()):
        return None
    return {"report_id": summary["report_id"], "counts": counts}


def class_counts(buckets: list[dict[str, Any]]) -> dict[str, int]:
    """Predicted-class counts summed over buckets."""
    total: dict[str, int] = {}
    for bucket in buckets:
        for label, n in (bucket.get("class_counts") or {}).items():
            total[label] = total.get(label, 0) + int(n)
    return total


async def measure(
    store: MonitoringStore, deployment_id: str, ref: dict[str, Any], now: datetime
) -> dict[str, Any] | None:
    """Score the last hour's predictions against ``ref`` and store the result; None when too few predictions."""
    counts = class_counts(await store.buckets(deployment_id, now - timedelta(minutes=WINDOW_MINUTES)))
    if sum(counts.values()) < MIN_PREDICTIONS:
        return None
    score = histogram.psi(ref["counts"], counts)
    status = status_of(score)
    await store.add_drift(deployment_id, DRIFT_INPUT, DRIFT_MEASURE, score, status, now)
    return {"input": DRIFT_INPUT, "measure": DRIFT_MEASURE, "score": score, "status": status, "at": now}
