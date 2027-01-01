"""Alert rules of a deployment and the evaluator that opens and resolves alerts from the metric buckets.

A deployment starts with ``DEFAULT_RULES``; they are stored the first time its rules are read or evaluated, so they
have ids and the Alert Rules dialog edits them like any other. Saving an empty list brings the defaults back.

Every collector tick the evaluator measures each enabled rule over its last ``for_minutes`` (at least one minute):

- ``error_rate`` and ``latency_p95_ms`` over the buckets of all versions (no requests = not breached; a latency
  rule also needs ``MIN_LATENCY_REQUESTS`` in the window);
- ``drift_psi`` breaches when every PSI score of the window (of the rule's ``feature``: an input feature or "predicted
  class"; any when empty) is above the threshold (and there is one);
- ``drift_mmd`` the same with the MMD of the recent input vectors (``drift.measure_inputs``); a rule on it is refused
  for a model without an input reference (``service.MonitoringService.replace_rules``);
- ``replica_restart`` is an event: a container's Docker restart count went up by at least ``threshold``; the alert is
  recorded already resolved;

A breached rule opens one alert (none while one is open); the alert resolves when the rule no longer breaches, is
disabled or removed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from backend.core.features.monitoring import histogram
from backend.core.features.monitoring.store import MonitoringStore

logger = logging.getLogger(__name__)

DEFAULT_RULES: list[dict[str, Any]] = [
    {"metric": "error_rate", "feature": None, "threshold": 0.01, "for_minutes": 5, "severity": "critical"},
    {"metric": "latency_p95_ms", "feature": None, "threshold": 200.0, "for_minutes": 10, "severity": "warning"},
    {"metric": "drift_psi", "feature": None, "threshold": 0.2, "for_minutes": 30, "severity": "warning"},
    {"metric": "replica_restart", "feature": None, "threshold": 1.0, "for_minutes": 0, "severity": "critical"},
]
RULE_METRICS: dict[str, str] = {
    "error_rate": "Error rate (0.01 = 1%)",
    "latency_p95_ms": "p95 latency (ms)",
    "drift_psi": "Input drift (PSI)",
    "drift_mmd": "Input drift (MMD)",
    "replica_restart": "Replica restarts",
}
# Starting values of a new rule of a metric the defaults do not cover.
EXTRA_RULE_START: dict[str, dict[str, Any]] = {
    "drift_mmd": {"threshold": 0.1, "for_minutes": 30, "severity": "warning"},
}


def rule_options() -> dict[str, Any]:
    """What the Alert Rules dialog offers for a new rule: each metric with the values a new rule starts from."""
    start = {r["metric"]: r for r in DEFAULT_RULES} | EXTRA_RULE_START
    return {
        "metrics": [
            {
                "metric": metric,
                "label": label,
                "takes_feature": metric in DRIFT_MEASURES,
                "threshold": float(start[metric]["threshold"]),
                "for_minutes": int(start[metric]["for_minutes"]),
                "severity": start[metric]["severity"],
            }
            for metric, label in RULE_METRICS.items()
        ],
        "severities": ["warning", "critical"],
    }


def rules_problem(rules: list[dict[str, Any]], longest_minutes: int) -> str | None:
    """Why the rules cannot be saved, or None: a value no check could ever meet, or the same rule twice (ISS-0465).
    ``longest_minutes`` is the history kept, so the longest window a check can measure."""
    seen: set[tuple[str, str, str]] = set()
    for rule in rules:
        if rule["threshold"] < 0 or rule["for_minutes"] < 0:
            return "Thresholds and durations cannot be negative"
        if rule["metric"] == "error_rate" and rule["threshold"] >= 1:
            return "The error rate threshold is a fraction below 1: 0.01 is 1%. A rate cannot be above 100%."
        if rule["for_minutes"] > longest_minutes:
            return (
                f"A duration cannot be longer than the {longest_minutes} minutes "
                f"({longest_minutes // 1440} days) of history that are kept"
            )
        # A warning and a critical rule of one metric are an escalation; two of one severity are a mistake.
        key = (rule["metric"], rule.get("feature") or "", rule["severity"])
        if key in seen:
            name = RULE_METRICS.get(rule["metric"], rule["metric"])
            return f"There are two {rule['severity']} rules for {name}; keep one"
        seen.add(key)
    return None


MIN_WINDOW_MINUTES = 1
# A p95 of a handful of requests is one slow request: no latency alert until the window holds this many (ISS-0269).
MIN_LATENCY_REQUESTS = 20
DRIFT_MEASURES = {"drift_psi": "psi", "drift_mmd": "mmd"}  # rule metric -> drift_scores.measure


async def effective_rules(store: MonitoringStore, project_id: str, deployment_id: str) -> list[dict[str, Any]]:
    """The deployment's rules; the defaults are stored first when it has none."""
    rules = await store.rules(project_id, deployment_id)
    if rules:
        return rules
    defaults = [{**rule, "rule_id": None, "enabled": True} for rule in DEFAULT_RULES]
    return await store.replace_rules(project_id, deployment_id, defaults)


def threshold_of(rules: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    """The first enabled rule on ``metric`` (the tiles compare against it)."""
    return next((r for r in rules if r["metric"] == metric and r["enabled"]), None)


def _window(rule: dict[str, Any], now: datetime) -> datetime:
    return now - timedelta(minutes=max(MIN_WINDOW_MINUTES, int(rule["for_minutes"])))


async def _breach(store: MonitoringStore, deployment_id: str, rule: dict[str, Any], now: datetime) -> tuple[bool, str]:
    """(breached, message) of one rule now."""
    metric, threshold, minutes = rule["metric"], float(rule["threshold"]), int(rule["for_minutes"])
    if metric in ("error_rate", "latency_p95_ms"):
        buckets = await store.buckets(deployment_id, _window(rule, now))
        requests = sum(b["requests"] for b in buckets)
        if requests == 0:
            return False, ""
        if metric == "error_rate":
            rate = sum(b["errors"] for b in buckets) / requests
            return rate > threshold, f"Error rate {rate:.1%} above {threshold:.1%} over the last {minutes} minutes"
        if requests < MIN_LATENCY_REQUESTS:
            return False, ""
        p95 = histogram.percentile(histogram.merge(b["latency_hist"] for b in buckets), 0.95)
        return (
            p95 is not None and p95 > threshold,
            f"p95 latency {p95 or 0:.0f} ms above {threshold:.0f} ms over the last {minutes} minutes ({requests} requests)",
        )
    if metric in DRIFT_MEASURES:
        measure = DRIFT_MEASURES[metric]
        scores = [
            d
            for d in await store.drift(deployment_id, _window(rule, now))
            if d["measure"] == measure and (rule.get("feature") in (None, "", d["input"]))
        ]
        if not scores or not all(d["score"] > threshold for d in scores):
            return False, ""
        worst = max(scores, key=lambda d: d["score"])
        return True, f"Drift on {worst['input']} ({measure.upper()} {worst['score']:.2f}) above {threshold:g}"
    return False, ""  # replica_restart: handled as an event


async def evaluate(
    store: MonitoringStore, project_id: str, deployment_id: str, now: datetime, restarted: list[str]
) -> None:
    """Open and resolve the deployment's alerts for this tick; ``restarted`` names containers Docker restarted."""
    rules = await effective_rules(store, project_id, deployment_id)
    enabled = {r["rule_id"]: r for r in rules if r["enabled"]}
    open_by_rule = {a["rule_id"]: a for a in await store.open_alerts(deployment_id) if a["rule_id"]}
    for rule_id, alert in open_by_rule.items():
        if rule_id not in enabled:
            await store.resolve_alert(alert["alert_id"], now)
    for rule_id, rule in enabled.items():
        if rule["metric"] == "replica_restart":
            if restarted and len(restarted) >= float(rule["threshold"]):
                names = ", ".join(sorted(restarted))
                await store.add_alert(
                    project_id, deployment_id, rule_id, rule["severity"], f"Restarted by Docker: {names}", now, now
                )
            continue
        breached, message = await _breach(store, deployment_id, rule, now)
        current = open_by_rule.get(rule_id)
        if breached and current is None:
            logger.info("Alert on deployment %s: %s", deployment_id, message)
            await store.add_alert(project_id, deployment_id, rule_id, rule["severity"], message, now)
        elif not breached and current is not None:
            await store.resolve_alert(current["alert_id"], now)
