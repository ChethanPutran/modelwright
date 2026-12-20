"""Request and response models of the monitoring and alert routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract

LATENCY_P50_EXAMPLE: list[dict[str, Any]] = [
    {"t": "2026-12-17T18:30:00Z", "v": 36},
    {"t": "2026-12-17T19:30:00Z", "v": 35},
    {"t": "2026-12-17T20:30:00Z", "v": 34},
    {"t": "2026-12-17T21:30:00Z", "v": 34},
    {"t": "2026-12-17T22:30:00Z", "v": 35},
    {"t": "2026-12-17T23:30:00Z", "v": 37},
    {"t": "2026-12-18T00:30:00Z", "v": 38},
    {"t": "2026-12-18T01:30:00Z", "v": 39},
    {"t": "2026-12-18T02:30:00Z", "v": 40},
    {"t": "2026-12-18T03:30:00Z", "v": 41},
    {"t": "2026-12-18T04:30:00Z", "v": 40},
    {"t": "2026-12-18T05:30:00Z", "v": 39},
    {"t": "2026-12-18T06:30:00Z", "v": 40},
    {"t": "2026-12-18T07:30:00Z", "v": 41},
    {"t": "2026-12-18T08:30:00Z", "v": 47},
    {"t": "2026-12-18T09:30:00Z", "v": 42},
    {"t": "2026-12-18T10:30:00Z", "v": 40},
    {"t": "2026-12-18T11:30:00Z", "v": 39},
    {"t": "2026-12-18T12:30:00Z", "v": 38},
    {"t": "2026-12-18T13:30:00Z", "v": 37},
    {"t": "2026-12-18T14:30:00Z", "v": 37},
    {"t": "2026-12-18T15:30:00Z", "v": 36},
    {"t": "2026-12-18T16:30:00Z", "v": 36},
    {"t": "2026-12-18T17:30:00Z", "v": 38},
]

LATENCY_P95_EXAMPLE: list[dict[str, Any]] = [
    {"t": "2026-12-17T18:30:00Z", "v": 84},
    {"t": "2026-12-17T19:30:00Z", "v": 82},
    {"t": "2026-12-17T20:30:00Z", "v": 80},
    {"t": "2026-12-17T21:30:00Z", "v": 80},
    {"t": "2026-12-17T22:30:00Z", "v": 83},
    {"t": "2026-12-17T23:30:00Z", "v": 87},
    {"t": "2026-12-18T00:30:00Z", "v": 90},
    {"t": "2026-12-18T01:30:00Z", "v": 92},
    {"t": "2026-12-18T02:30:00Z", "v": 94},
    {"t": "2026-12-18T03:30:00Z", "v": 95},
    {"t": "2026-12-18T04:30:00Z", "v": 92},
    {"t": "2026-12-18T05:30:00Z", "v": 90},
    {"t": "2026-12-18T06:30:00Z", "v": 93},
    {"t": "2026-12-18T07:30:00Z", "v": 96},
    {"t": "2026-12-18T08:30:00Z", "v": 140},
    {"t": "2026-12-18T09:30:00Z", "v": 104},
    {"t": "2026-12-18T10:30:00Z", "v": 95},
    {"t": "2026-12-18T11:30:00Z", "v": 92},
    {"t": "2026-12-18T12:30:00Z", "v": 90},
    {"t": "2026-12-18T13:30:00Z", "v": 88},
    {"t": "2026-12-18T14:30:00Z", "v": 86},
    {"t": "2026-12-18T15:30:00Z", "v": 85},
    {"t": "2026-12-18T16:30:00Z", "v": 84},
    {"t": "2026-12-18T17:30:00Z", "v": 91},
]


class TimePoint(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"t": "2026-12-18T14:00:00Z", "v": 140}
    t: datetime = Field(description="bucket start")
    v: float | None = Field(None)


class MonitoringTile(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "inputs_drifting",
        "label": "Inputs drifting",
        "value": 1,
        "display": "1 of 4",
        "detail": None,
        "status": "warning",
    }
    key: Literal["requests", "error_rate", "latency_p95", "inputs_drifting"]
    label: str
    value: float
    display: str = Field(description="formatted by the backend, e.g. '0.2%', '1 of 4'")
    detail: str | None = Field(None, description="e.g. 'peak 6.1 per minute', 'under 1%'")
    status: Literal["good", "warning", "critical"] | None = Field(None)


class ClassShare(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"label": "Moderate", "reference": 0.23, "current": 0.31}
    label: str
    short_label: str | None = Field(None, description="abbreviated class name for chart axes, e.g. 'Prolif.'")
    reference: float = Field(description="share in training data, 0..1")
    current: float = Field(description="share in the window, 0..1")


class DriftRow(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "input": "brightness",
        "measure": "psi",
        "score": 0.24,
        "status": "warning",
        "since": "2026-12-18T09:00:00Z",
    }
    input: str = Field(description="feature name, e.g. 'brightness', 'embedding (512-d)'")
    measure: Literal["psi", "mmd", "ks"]
    score: float
    status: Literal["good", "warning", "critical"]
    since: datetime | None = Field(None, description="when it crossed the threshold")


class MonitoringBannerLink(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "label": "Check the Canon slice",
        "evaluation_report_id": "e3c1a7b2-0d4e-4f61-b1a8-6f0e2d3c4b5a",
        "slice": "Camera: Canon",
    }
    label: str = Field(description="link text written by the backend")
    evaluation_report_id: str = Field(description="evaluation report to open")
    slice: str | None = Field(None, description="slice of that report the alert concerns")


class DeploymentMonitoring(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "window": "24h",
        "tiles": [
            {
                "key": "requests",
                "label": "Requests",
                "value": 4812,
                "display": "4,812",
                "detail": "peak 6.1 per minute",
                "status": None,
            },
            {
                "key": "error_rate",
                "label": "Error rate",
                "value": 0.002,
                "display": "0.2%",
                "detail": "under 1%",
                "status": "good",
            },
            {
                "key": "latency_p95",
                "label": "Latency p95",
                "value": 91,
                "display": "91 ms",
                "detail": "under 200 ms",
                "status": "good",
            },
            {
                "key": "inputs_drifting",
                "label": "Inputs drifting",
                "value": 1,
                "display": "1 of 4",
                "detail": None,
                "status": "warning",
            },
        ],
        "latency_p50": LATENCY_P50_EXAMPLE,
        "latency_p95": LATENCY_P95_EXAMPLE,
        "classes": [
            {"label": "No DR", "reference": 0.5, "current": 0.44},
            {"label": "Mild", "reference": 0.13, "current": 0.12},
            {"label": "Moderate", "reference": 0.23, "current": 0.31},
            {"label": "Severe", "reference": 0.08, "current": 0.08},
            {"label": "Proliferative", "short_label": "Prolif.", "reference": 0.06, "current": 0.05},
        ],
        "drift": [
            {
                "input": "brightness",
                "measure": "psi",
                "score": 0.24,
                "status": "warning",
                "since": "2026-12-18T03:30:00Z",
            },
            {"input": "contrast", "measure": "psi", "score": 0.08, "status": "good", "since": None},
            {"input": "image size", "measure": "psi", "score": 0.02, "status": "good", "since": None},
            {"input": "embedding (512-d)", "measure": "mmd", "score": 0.031, "status": "good", "since": None},
        ],
        "banner": (
            'input drift on "brightness" (PSI 0.24) since 09:00. Images from the new Canon camera look darker than'
            " the training data."
        ),
        "banner_severity": "warning",
        "banner_link": {
            "label": "Check the Canon slice",
            "evaluation_report_id": "e3c1a7b2-0d4e-4f61-b1a8-6f0e2d3c4b5a",
            "slice": "Camera: Canon",
        },
    }
    window: str
    tiles: list[MonitoringTile]
    latency_p50: list[TimePoint]
    latency_p95: list[TimePoint]
    classes: list[ClassShare] = Field(description="empty for regression and LMs")
    drift: list[DriftRow]
    banner: str | None = Field(None, description="backend-written summary of the worst open alert")
    banner_severity: Literal["warning", "critical", "info"] | None = Field(None, description="severity of that alert")
    banner_link: MonitoringBannerLink | None = Field(None, description="where to look next, e.g. the slice it hits")


class AlertRule(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "rule_id": "rl_drift",
        "metric": "drift_psi",
        "feature": None,
        "threshold": 0.2,
        "for_minutes": 10,
        "severity": "warning",
        "enabled": True,
    }
    rule_id: str | None = Field(None, description="None when creating")
    metric: Literal["error_rate", "latency_p95_ms", "drift_psi", "drift_mmd", "replica_restart"]
    feature: str | None = Field(None, description="for drift rules; None = any input")
    threshold: float
    for_minutes: int = Field(description="condition must hold this long")
    severity: Literal["warning", "critical"]
    enabled: bool


class AlertRuleMetricOption(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "metric": "latency_p95_ms",
        "label": "p95 latency (ms)",
        "takes_feature": False,
        "threshold": 200.0,
        "for_minutes": 10,
        "severity": "warning",
    }
    metric: Literal["error_rate", "latency_p95_ms", "drift_psi", "drift_mmd", "replica_restart"]
    label: str
    takes_feature: bool = Field(description="the rule may name one input (drift rules); otherwise it covers all")
    threshold: float = Field(description="the threshold a new rule of this metric starts with")
    for_minutes: int
    severity: Literal["warning", "critical"]


class AlertRuleOptions(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "metrics": [AlertRuleMetricOption.EXAMPLE],
        "severities": ["warning", "critical"],
    }
    metrics: list[AlertRuleMetricOption]
    severities: list[Literal["warning", "critical"]]


class DeploymentAlert(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "alert_id": "al_91c2",
        "severity": "warning",
        "status": "resolved",
        "message": "p95 latency spike to 140 ms",
        "rule_id": "rl_latency",
        "started_at": "2026-12-18T14:12:00Z",
        "resolved_at": "2026-12-18T14:21:00Z",
    }
    alert_id: str
    severity: Literal["warning", "critical", "info"]
    status: Literal["open", "resolved"]
    message: str
    rule_id: str | None = Field(None)
    started_at: datetime
    resolved_at: datetime | None = Field(None)


ALERTS_EXAMPLE: dict[str, Any] = {
    "items": [
        {
            "alert_id": "al_93f0",
            "severity": "warning",
            "status": "open",
            "message": "Input drift on brightness above 0.2",
            "rule_id": "rl_drift",
            "started_at": "2026-12-18T03:42:00Z",
            "resolved_at": None,
        },
        {
            "alert_id": "al_91c2",
            "severity": "warning",
            "status": "resolved",
            "message": "p95 latency spike to 140 ms resolved",
            "rule_id": "rl_latency",
            "started_at": "2026-12-18T08:42:00Z",
            "resolved_at": "2026-12-18T08:51:00Z",
        },
        {
            "alert_id": "al_8d17",
            "severity": "critical",
            "status": "resolved",
            "message": "Replica 2 restarted after an out-of-memory error",
            "rule_id": None,
            "started_at": "2026-12-17T16:33:00Z",
            "resolved_at": "2026-12-17T16:33:00Z",
        },
    ],
    "next_cursor": None,
}
