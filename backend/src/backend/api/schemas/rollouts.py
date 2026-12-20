"""Request and response models of the rollout routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.monitoring import TimePoint

ROLLOUT_BASELINE_EXAMPLE: list[dict[str, Any]] = [
    {"t": "2026-12-18T04:10:00Z", "v": 90},
    {"t": "2026-12-18T04:14:13Z", "v": 92},
    {"t": "2026-12-18T04:18:25Z", "v": 88},
    {"t": "2026-12-18T04:22:38Z", "v": 91},
    {"t": "2026-12-18T04:26:51Z", "v": 93},
    {"t": "2026-12-18T04:31:03Z", "v": 89},
    {"t": "2026-12-18T04:35:16Z", "v": 90},
    {"t": "2026-12-18T04:39:28Z", "v": 94},
    {"t": "2026-12-18T04:43:41Z", "v": 92},
    {"t": "2026-12-18T04:47:54Z", "v": 91},
    {"t": "2026-12-18T04:52:06Z", "v": 90},
    {"t": "2026-12-18T04:56:19Z", "v": 89},
    {"t": "2026-12-18T05:00:32Z", "v": 93},
    {"t": "2026-12-18T05:04:44Z", "v": 95},
    {"t": "2026-12-18T05:08:57Z", "v": 91},
    {"t": "2026-12-18T05:13:09Z", "v": 90},
    {"t": "2026-12-18T05:17:22Z", "v": 92},
    {"t": "2026-12-18T05:21:35Z", "v": 91},
    {"t": "2026-12-18T05:25:47Z", "v": 89},
    {"t": "2026-12-18T05:30:00Z", "v": 90},
]

ROLLOUT_CANDIDATE_EXAMPLE: list[dict[str, Any]] = [
    {"t": "2026-12-18T04:10:00Z", "v": 84},
    {"t": "2026-12-18T04:14:13Z", "v": 81},
    {"t": "2026-12-18T04:18:25Z", "v": 79},
    {"t": "2026-12-18T04:22:38Z", "v": 83},
    {"t": "2026-12-18T04:26:51Z", "v": 80},
    {"t": "2026-12-18T04:31:03Z", "v": 78},
    {"t": "2026-12-18T04:35:16Z", "v": 82},
    {"t": "2026-12-18T04:39:28Z", "v": 85},
    {"t": "2026-12-18T04:43:41Z", "v": 79},
    {"t": "2026-12-18T04:47:54Z", "v": 80},
    {"t": "2026-12-18T04:52:06Z", "v": 81},
    {"t": "2026-12-18T04:56:19Z", "v": 77},
    {"t": "2026-12-18T05:00:32Z", "v": 80},
    {"t": "2026-12-18T05:04:44Z", "v": 83},
    {"t": "2026-12-18T05:08:57Z", "v": 79},
    {"t": "2026-12-18T05:13:09Z", "v": 78},
    {"t": "2026-12-18T05:17:22Z", "v": 81},
    {"t": "2026-12-18T05:21:35Z", "v": 80},
    {"t": "2026-12-18T05:25:47Z", "v": 79},
    {"t": "2026-12-18T05:30:00Z", "v": 80},
]


class RolloutSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "rollout_id": "ro_5c2e",
        "deployment_id": "7f3a2c1e-9b44-4d2a-8f0e-2b1d6c3a9e10",
        "model_name": "retina-classifier",
        "baseline_version": 3,
        "candidate_version": 4,
        "strategy": "canary",
        "status": "running",
        "candidate_percent": 10,
        "started_at": "2026-12-18T04:10:00Z",
        "started_by": "Chethan",
        "ended_at": None,
    }
    rollout_id: str
    deployment_id: str
    model_name: str
    baseline_version: int
    candidate_version: int
    strategy: str
    status: Literal["running", "paused", "completed", "rolled_back", "failed"]
    candidate_percent: int
    started_at: datetime
    started_by: str | None = Field(None)
    ended_at: datetime | None = Field(None)


class RolloutStage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "percent": 10,
        "soak_minutes": 120,
        "status": "current",
        "started_at": "2026-12-18T09:40:00Z",
        "note": None,
    }
    percent: int = Field(description="candidate traffic share, 1..100")
    soak_minutes: int = Field(description="time before the next stage")
    status: Literal["pending", "current", "done", "stopped"] = Field(
        description="stopped: the stage the rollout was in when it was rolled back or failed"
    )
    started_at: datetime | None = Field(None)
    elapsed_minutes: int | None = Field(None, description="how long the current stage has run, by the server's clock")
    note: str | None = Field(None, description="e.g. 'v3 kept 7 days' for the final stage")


class Guardrail(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "metric": "latency_p95_ms",
        "label": "Latency p95",
        "limit": 120,
        "status": "passing",
        "candidate_value": 80,
        "detail": "v4 80 ms vs limit 120 ms",
        "min_samples": None,
    }
    metric: Literal["error_rate", "latency_p95_ms", "accuracy_on_feedback"]
    label: str
    limit: float
    status: Literal["passing", "watching", "failing"]
    candidate_value: float | None = Field(None)
    detail: str = Field(description="e.g. 'v4 80 ms vs limit 120 ms', '38 labelled requests so far; needs 100'")
    min_samples: int | None = Field(None)


class RolloutComparisonTile(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "errors_candidate",
        "label": "Errors v4",
        "display": "0.1%",
        "detail": "1 of 492",
    }
    key: Literal["errors_baseline", "errors_candidate", "agreement"]
    label: str
    display: str
    detail: str


class Rollout(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "summary": {
            "rollout_id": "ro_5c2e",
            "deployment_id": "7f3a2c1e-9b44-4d2a-8f0e-2b1d6c3a9e10",
            "model_name": "retina-classifier",
            "baseline_version": 3,
            "candidate_version": 4,
            "strategy": "canary",
            "status": "running",
            "candidate_percent": 10,
            "started_at": "2026-12-18T04:10:00Z",
            "started_by": "Chethan",
            "ended_at": None,
        },
        "stages": [
            {
                "percent": 10,
                "soak_minutes": 120,
                "status": "current",
                "started_at": "2026-12-18T04:10:00Z",
                "elapsed_minutes": 80,
                "note": None,
            },
            {"percent": 25, "soak_minutes": 120, "status": "pending", "started_at": None, "note": None},
            {"percent": 50, "soak_minutes": 240, "status": "pending", "started_at": None, "note": None},
            {"percent": 100, "soak_minutes": 0, "status": "pending", "started_at": None, "note": "v3 kept 7 days"},
        ],
        "guardrails": [
            {
                "metric": "error_rate",
                "label": "Error rate",
                "limit": 0.01,
                "status": "passing",
                "candidate_value": 0.001,
                "detail": "v4 0.1% vs limit 1%",
                "min_samples": None,
            },
            {
                "metric": "latency_p95_ms",
                "label": "Latency p95",
                "limit": 120,
                "status": "passing",
                "candidate_value": 80,
                "detail": "v4 80 ms vs limit 120 ms",
                "min_samples": None,
            },
            {
                "metric": "accuracy_on_feedback",
                "label": "Accuracy on labelled feedback",
                "limit": 0.85,
                "status": "watching",
                "candidate_value": None,
                "detail": "38 labelled requests so far; needs 100",
                "min_samples": 100,
            },
        ],
        "rollback_after_minutes": 10,
        "rollback_notifies_team": True,
        "tiles": [
            {"key": "errors_baseline", "label": "Errors v3", "display": "0.2%", "detail": "9 of 4,410"},
            {"key": "errors_candidate", "label": "Errors v4", "display": "0.1%", "detail": "1 of 492"},
            {"key": "agreement", "label": "Agreement v3 ↔ v4", "display": "94%", "detail": "same grade"},
        ],
        "next_action": "promote",
        "next_percent": 25,
    }
    summary: RolloutSummary
    stages: list[RolloutStage]
    guardrails: list[Guardrail]
    rollback_after_minutes: int
    rollback_notifies_team: bool = Field(False, description="the project's members are notified on automatic rollback")
    tiles: list[RolloutComparisonTile]
    next_action: Literal["promote", "complete"] | None = Field(
        None, description="label for the promote button ('Promote to 25%')"
    )
    next_percent: int | None = Field(None)


class RolloutCreateStagesItem(Contract):
    percent: int
    soak_minutes: int


class RolloutCreateGuardrailsItem(Contract):
    metric: str
    limit: float
    min_samples: int | None = Field(None)


class RolloutCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "candidate_version": 4,
        "strategy": "canary",
        "stages": [
            {"percent": 10, "soak_minutes": 120},
            {"percent": 25, "soak_minutes": 120},
            {"percent": 50, "soak_minutes": 240},
            {"percent": 100, "soak_minutes": 0},
        ],
        "guardrails": [
            {"metric": "error_rate", "limit": 0.01, "min_samples": None},
            {"metric": "latency_p95_ms", "limit": 120, "min_samples": None},
            {"metric": "accuracy_on_feedback", "limit": 0.85, "min_samples": 100},
        ],
        "rollback_after_minutes": 10,
        "keep_baseline_days": 7,
    }
    candidate_version: int = Field(description="registry version of the same model")
    strategy: Literal["canary", "ab", "blue_green"]
    stages: list[RolloutCreateStagesItem] | None = Field(None)
    guardrails: list[RolloutCreateGuardrailsItem] | None = Field(None)
    rollback_after_minutes: int | None = Field(None, description="guardrail must fail this long")
    keep_baseline_days: int | None = Field(None)


class RolloutSeries(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "metric": "latency_p95_ms",
        "baseline": ROLLOUT_BASELINE_EXAMPLE,
        "candidate": ROLLOUT_CANDIDATE_EXAMPLE,
    }
    metric: str
    baseline: list[TimePoint]
    candidate: list[TimePoint]


ROLLOUTS_EXAMPLE: dict[str, Any] = {"items": [RolloutSummary.EXAMPLE], "next_cursor": None}
