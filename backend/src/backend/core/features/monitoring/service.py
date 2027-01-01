"""The Monitoring screen's data, computed per request from the buckets, drift scores and alerts (d21 Monitoring)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.core.features.deployment.deployments import Deployments
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.monitoring import alerts, drift, histogram
from backend.core.features.monitoring.collector import RETENTION_DAYS
from backend.core.features.monitoring.store import MonitoringStore
from backend.core.features.registry.model_files import model_uri_of

# window -> (length, point spacing) of the latency series
WINDOWS: dict[str, tuple[timedelta, timedelta]] = {
    "1h": (timedelta(hours=1), timedelta(minutes=1)),
    "24h": (timedelta(hours=24), timedelta(hours=1)),
    "7d": (timedelta(days=7), timedelta(hours=6)),
    "30d": (timedelta(days=30), timedelta(days=1)),
}
DEFAULT_WINDOW = "24h"
SEVERITY_RANK = {"critical": 0, "warning": 1, "info": 2}
SHORT_LABEL_CHARS = 8
NO_INPUT_REFERENCE = (
    "A drift_mmd rule needs the model's input reference (input_reference.json, written when a Model Studio graph is"
    " trained); this deployment's model has none (a language model, or trained before input references existed)."
    " Retrain the model to measure input drift, or remove the rule."
)
NO_REFERENCE = (
    "Prediction drift is not measured: this model has no evaluation report to compare its predictions with."
    " Evaluate the model to set the reference."
)


class MonitoringError(ValueError):
    """A monitoring request that cannot be served, explained."""


def _align(moment: datetime, step: timedelta) -> datetime:
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    return epoch + ((moment - epoch) // step) * step


def _series(
    buckets: list[dict[str, Any]], start: datetime, step: timedelta, points: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(p50, p95) points from ``start``, one per ``step``; a point without requests has v None."""
    hists: list[list[list[int]]] = [[] for _ in range(points)]
    for bucket in buckets:
        index = int((bucket["bucket_start"] - start) // step)
        if 0 <= index < points:
            hists[index].append(bucket["latency_hist"])
    p50: list[dict[str, Any]] = []
    p95: list[dict[str, Any]] = []
    for i, group in enumerate(hists):
        merged = histogram.merge(group)
        t = start + i * step
        p50.append({"t": t, "v": histogram.percentile(merged, 0.5)})
        p95.append({"t": t, "v": histogram.percentile(merged, 0.95)})
    return p50, p95


def _per_minute_peak(buckets: list[dict[str, Any]]) -> float | None:
    minutes: dict[datetime, int] = {}
    for bucket in buckets:
        minutes[bucket["bucket_start"]] = minutes.get(bucket["bucket_start"], 0) + bucket["requests"]
    return float(max(minutes.values())) if minutes else None


def traffic(buckets: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals of a set of buckets: requests, error rate, p50/p95 and the busiest minute."""
    requests = sum(b["requests"] for b in buckets)
    errors = sum(b["errors"] for b in buckets)
    merged = histogram.merge(b["latency_hist"] for b in buckets)
    return {
        "requests": requests,
        "error_rate": errors / requests if requests else 0.0,
        "latency_p50_ms": histogram.percentile(merged, 0.5),
        "latency_p95_ms": histogram.percentile(merged, 0.95),
        "peak_per_minute": _per_minute_peak(buckets),
    }


def _drift_rows(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest score per input, with when its current non-good streak began."""
    by_input: dict[str, list[dict[str, Any]]] = {}
    for score in scores:
        by_input.setdefault(score["input"], []).append(score)
    rows = []
    for name, history in by_input.items():
        latest = history[-1]
        since = None
        if latest["status"] != "good":
            for score in reversed(history):
                if score["status"] == "good":
                    break
                since = score["at"]
        rows.append(
            {
                "input": name,
                "measure": latest["measure"],
                "score": latest["score"],
                "status": latest["status"],
                "since": since,
            }
        )
    return rows


def _tiles(
    totals: dict[str, Any], rules: list[dict[str, Any]], drift_rows: list[dict[str, Any]], drift_note: str | None
) -> list[dict[str, Any]]:
    requests = totals["requests"]
    peak = totals["peak_per_minute"]
    tiles: list[dict[str, Any]] = [
        {
            "key": "requests",
            "label": "Requests",
            "value": requests,
            "display": f"{requests:,}",
            "detail": f"peak {peak:g} per minute" if peak else None,
            "status": None,
        }
    ]
    error_rule = alerts.threshold_of(rules, "error_rate")
    rate = totals["error_rate"]
    if requests:
        over = error_rule is not None and rate > error_rule["threshold"]
        tiles.append(
            {
                "key": "error_rate",
                "label": "Error rate",
                "value": rate,
                "display": f"{rate * 100:.1f}%",
                "detail": f"{'over' if over else 'under'} {error_rule['threshold']:.0%}" if error_rule else None,
                "status": (error_rule["severity"] if over else "good") if error_rule else None,
            }
        )
    else:
        tiles.append(
            {
                "key": "error_rate",
                "label": "Error rate",
                "value": 0,
                "display": "—",
                "detail": "no requests",
                "status": None,
            }
        )
    p95 = totals["latency_p95_ms"]
    latency_rule = alerts.threshold_of(rules, "latency_p95_ms")
    if p95 is not None:
        over = latency_rule is not None and p95 > latency_rule["threshold"]
        tiles.append(
            {
                "key": "latency_p95",
                "label": "Latency p95",
                "value": p95,
                "display": f"{p95:.0f} ms",
                "detail": f"{'over' if over else 'under'} {latency_rule['threshold']:.0f} ms" if latency_rule else None,
                "status": (latency_rule["severity"] if over else "good") if latency_rule else None,
            }
        )
    else:
        tiles.append(
            {
                "key": "latency_p95",
                "label": "Latency p95",
                "value": 0,
                "display": "—",
                "detail": "no requests",
                "status": None,
            }
        )
    drifting = [r for r in drift_rows if r["status"] != "good"]
    worst = min((r["status"] for r in drifting), key=lambda s: SEVERITY_RANK[s], default=None)
    tiles.append(
        {
            "key": "inputs_drifting",
            "label": "Inputs drifting",
            "value": len(drifting),
            "display": f"{len(drifting)} of {len(drift_rows)}" if drift_rows else "—",
            "detail": drift_note,
            "status": worst or ("good" if drift_rows else None),
        }
    )
    return tiles


def _classes(reference: dict[str, Any] | None, current: dict[str, int]) -> list[dict[str, Any]]:
    if reference is None:
        return []
    ref = histogram.shares(reference["counts"])
    now = histogram.shares(current)
    labels = list(reference["counts"]) + sorted(set(current) - set(reference["counts"]))
    return [
        {
            "label": label,
            "short_label": label[: SHORT_LABEL_CHARS - 1] + "." if len(label) > SHORT_LABEL_CHARS else None,
            "reference": round(ref.get(label, 0.0), 4),
            "current": round(now.get(label, 0.0), 4),
        }
        for label in labels
    ]


async def traffic_24h(store: MonitoringStore, deployment_id: str, now: datetime | None = None) -> dict[str, Any] | None:
    """The last 24 hours' traffic of a deployment (DeploymentDetail.traffic_24h), or None when nothing was recorded."""
    now = now or datetime.now(UTC)
    buckets = await store.buckets(deployment_id, now - WINDOWS["24h"][0])
    if not buckets:
        return None
    return {"window": "24h", **traffic(buckets)}


class MonitoringService:
    """Monitoring views, alerts and alert rules of the project's deployments."""

    def __init__(self, store: MonitoringStore, deployments: Deployments, reports: EvaluationReports) -> None:
        self.store = store
        self.deployments = deployments
        self.reports = reports

    async def _deployment(self, project_id: str, deployment_id: str) -> dict[str, Any]:
        return await self.deployments.step(project_id, deployment_id)

    async def metrics(
        self, project_id: str, deployment_id: str, window: str, now: datetime | None = None
    ) -> dict[str, Any]:
        """Tiles, latency series, class shares, drift and banner of one deployment over ``window``."""
        if window not in WINDOWS:
            raise MonitoringError(f"Unknown window {window!r}; use one of {', '.join(WINDOWS)}")
        now = now or datetime.now(UTC)
        step = await self._deployment(project_id, deployment_id)
        dep_id = str(step["job_id"])
        length, spacing = WINDOWS[window]
        points = int(length / spacing)
        start = _align(now, spacing) - (points - 1) * spacing
        buckets = await self.store.buckets(dep_id, start)
        totals = traffic(buckets)
        p50, p95 = _series(buckets, start, spacing, points)
        rules = await alerts.effective_rules(self.store, project_id, dep_id)
        reference = await drift.reference(self.reports, project_id, model_uri_of(step))
        inputs_ref = await asyncio.to_thread(drift.input_reference, model_uri_of(step))
        current = drift.class_counts(buckets)
        drift_rows = _drift_rows(await self.store.drift(dep_id, start))
        classifier = reference is not None or bool(current)
        note = None
        if not drift_rows:
            waits = [f"{drift.MIN_PREDICTIONS} predictions"] if reference is not None else []
            waits += [f"{drift.MIN_INPUTS} inputs"] if inputs_ref is not None else []
            if waits:
                note = f"needs {' or '.join(waits)} in an hour"
            elif classifier:
                note = "no reference: evaluate the model"
            else:
                note = "no input reference or evaluation report"
        banner = await self._banner(dep_id, reference, classifier, rules)
        return {
            "window": window,
            "tiles": _tiles(totals, rules, drift_rows, note),
            "latency_p50": p50,
            "latency_p95": p95,
            "classes": _classes(reference, current),
            "drift": drift_rows,
            **banner,
        }

    async def _banner(
        self, deployment_id: str, reference: dict[str, Any] | None, classifier: bool, rules: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """The worst open alert (drift alerts link to the reference report), else why drift is not measured."""
        open_alerts = await self.store.open_alerts(deployment_id)
        if open_alerts:
            worst = sorted(
                open_alerts, key=lambda a: (SEVERITY_RANK.get(a["severity"], 3), -a["started_at"].timestamp())
            )[0]
            metric = next((r["metric"] for r in rules if r["rule_id"] == worst["rule_id"]), "")
            drift_alert = metric.startswith("drift")
            return {
                "banner": worst["message"],
                "banner_severity": worst["severity"],
                "banner_link": (
                    {
                        "label": "Open the evaluation report",
                        "evaluation_report_id": reference["report_id"],
                        "slice": None,
                    }
                    if drift_alert and reference
                    else None
                ),
            }
        if classifier and reference is None:
            return {"banner": NO_REFERENCE, "banner_severity": "info", "banner_link": None}
        return {"banner": None, "banner_severity": None, "banner_link": None}

    async def alerts(
        self, project_id: str, deployment_id: str, status: str | None, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """A page of the deployment's alerts, open first then newest."""
        step = await self._deployment(project_id, deployment_id)
        return await self.store.alerts(project_id, str(step["job_id"]), status, offset, limit)

    async def rules(self, project_id: str, deployment_id: str) -> list[dict[str, Any]]:
        """The deployment's alert rules (the defaults until edited)."""
        step = await self._deployment(project_id, deployment_id)
        return await alerts.effective_rules(self.store, project_id, str(step["job_id"]))

    async def replace_rules(
        self, project_id: str, deployment_id: str, rules: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Replace the deployment's rules; an empty list restores the defaults."""
        problem = alerts.rules_problem(rules, RETENTION_DAYS * 24 * 60)
        if problem:
            raise MonitoringError(problem)
        step = await self._deployment(project_id, deployment_id)
        dep_id = str(step["job_id"])
        if any(rule["metric"] == "drift_mmd" for rule in rules):
            if await asyncio.to_thread(drift.input_reference, model_uri_of(step)) is None:
                raise MonitoringError(NO_INPUT_REFERENCE)
        await self.store.replace_rules(project_id, dep_id, rules)
        return await alerts.effective_rules(self.store, project_id, dep_id)
