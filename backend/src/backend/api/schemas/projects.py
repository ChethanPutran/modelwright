"""Request and response models of the projects routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import ModelVersionSummary


class BestMetric(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "val_accuracy",
        "label": "Best validation accuracy",
        "value": 0.912,
        "run_number": 11,
        "execution_id": "e11...",
        "delta": 0.034,
        "delta_vs_run_number": 7,
    }
    name: str = Field(description="metric key")
    label: str = Field(description="display label from the backend")
    value: float
    run_number: int
    execution_id: str
    delta: float | None = Field(None, description="improvement over the previous best")
    delta_vs_run_number: int | None = Field(None)


class DeploymentHealthSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "deployment_id": "d_42",
        "health": "healthy",
        "replicas": 2,
        "requests_24h": 4812,
    }
    deployment_id: str
    health: Literal["healthy", "degraded", "down", "unknown"]
    replicas: int
    requests_24h: int | None = Field(None)


class MetricValue(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "macro_f1", "label": "Macro F1", "value": 0.871}
    name: str
    label: str
    value: float


class ModelCounts(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"registered": 4, "in_production": 1}
    registered: int
    in_production: int


class ProductionModelCard(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "model_version": {
            "model_id": "m_retina",
            "name": "retina-classifier",
            "version": 3,
            "description": "ResNet-18 fine-tune · int8",
            "size_bytes": 11744051,
        },
        "metrics": [{"name": "accuracy", "label": "Accuracy", "value": 0.903}],
        "deployment": {"deployment_id": "d_42", "health": "healthy", "replicas": 2, "requests_24h": 4812},
        "evaluation_report_uri": None,
    }
    model_version: ModelVersionSummary = Field(description="shared, defined by the Models screen")
    metrics: list[MetricValue]
    deployment: DeploymentHealthSummary | None = Field(None)
    evaluation_report_uri: str | None = Field(None, description="opens the Evaluation report")


class ProjectCandidate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "u_7a1", "name": "Asha K", "email": "asha@example.com"}
    id: str
    name: str
    email: str


class ProjectDetail(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "p_3f9a1c2b7d10",
        "name": "Vision experiments",
        "description": "Retina grading",
        "created_at": "2026-12-03T09:14:00Z",
        "role": "admin",
        "member_count": 4,
        "notes": None,
    }
    id: str
    name: str
    description: str | None = Field(None)
    created_at: datetime
    role: Literal["viewer", "developer", "maintainer", "admin"]
    member_count: int
    notes: str | None = Field(None, description="markdown")


class ProjectOverview(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "runs": {"total": 12, "completed": 9, "running": 1, "failed": 2},
        "best_metric": {
            "name": "val_accuracy",
            "label": "Best validation accuracy",
            "value": 0.912,
            "run_number": 11,
            "execution_id": "e11...",
            "delta": 0.034,
            "delta_vs_run_number": 7,
        },
        "metric_series": [
            {"run_number": 1, "execution_id": "e1...", "value": 0.71},
            {"run_number": 2, "execution_id": "e2...", "value": 0.74},
            {"run_number": 3, "execution_id": "e3...", "value": 0.73},
            {"run_number": 4, "execution_id": "e4...", "value": 0.79},
            {"run_number": 5, "execution_id": "e5...", "value": 0.81},
            {"run_number": 6, "execution_id": "e6...", "value": 0.8},
            {"run_number": 7, "execution_id": "e7...", "value": 0.878},
            {"run_number": 8, "execution_id": "e8...", "value": 0.86},
            {"run_number": 9, "execution_id": "e9...", "value": 0.89},
            {"run_number": 11, "execution_id": "e11...", "value": 0.912},
            {"run_number": 12, "execution_id": "e12...", "value": 0.905},
        ],
        "models": {"registered": 4, "in_production": 1},
        "gpu_hours_month": 18.4,
        "gpu_hours_budget": 40.0,
        "storage_bytes": 4509715660,
        "artifact_count": 31,
        "production_model": {
            "model_version": {
                "model_id": "m_retina",
                "name": "retina-classifier",
                "version": 3,
                "description": "ResNet-18 fine-tune · int8",
                "size_bytes": 11744051,
            },
            "metrics": [
                {"name": "accuracy", "label": "Accuracy", "value": 0.903},
                {"name": "macro_f1", "label": "Macro F1", "value": 0.871},
            ],
            "deployment": {"deployment_id": "d_42", "health": "healthy", "replicas": 2, "requests_24h": 4812},
            "evaluation_report_uri": "var/models/retina/eval/report.json",
        },
        "recent_runs": [
            {
                "run_number": 12,
                "execution_id": "e12...",
                "pipeline_name": "retina-finetune",
                "status": "running",
                "metric_value": 0.905,
                "duration_seconds": 2460,
            },
            {
                "run_number": 11,
                "execution_id": "e11...",
                "pipeline_name": "retina-finetune",
                "status": "completed",
                "metric_value": 0.912,
                "duration_seconds": 4320,
            },
            {
                "run_number": 10,
                "execution_id": "e10...",
                "pipeline_name": "retina-sweep-trial",
                "status": "failed",
                "metric_value": None,
                "duration_seconds": 180,
            },
            {
                "run_number": 9,
                "execution_id": "e9...",
                "pipeline_name": "retina-finetune",
                "status": "completed",
                "metric_value": 0.89,
                "duration_seconds": 3480,
            },
            {
                "run_number": 8,
                "execution_id": "e8...",
                "pipeline_name": "data-prep",
                "status": "completed",
                "metric_value": None,
                "duration_seconds": 360,
            },
        ],
        "metric_label": "Validation accuracy",
        "metric_short_label": "Val acc",
    }
    runs: RunCounts
    best_metric: BestMetric | None = Field(None)
    metric_series: list[RunMetricPoint] = Field(description="one point per run that has the metric, oldest first")
    models: ModelCounts | None = Field(None, description="null until the model registry exists")
    gpu_hours_month: float | None = Field(
        None, description="GPU hours used this month; null while steps do not record GPU time (ISS-0102)"
    )
    gpu_hours_budget: float | None = Field(None)
    storage_bytes: int
    artifact_count: int
    production_model: ProductionModelCard | None = Field(None)
    recent_runs: list[OverviewRun] = Field(
        default_factory=list, description="the project's newest runs (up to 5), newest first"
    )
    metric_label: str | None = Field(None, description="name of the charted metric, e.g. 'Validation accuracy'")
    metric_short_label: str | None = Field(None, description="column heading of the headline metric in recent_runs")


class OverviewRun(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "run_number": 11,
        "execution_id": "e11...",
        "pipeline_name": "retina-finetune",
        "status": "completed",
        "metric_value": 0.912,
        "duration_seconds": 4320,
    }
    run_number: int = Field(description="per-project sequence number shown as #N")
    execution_id: str
    pipeline_name: str
    status: Literal["pending", "running", "paused", "completed", "failed", "cancelled", "interrupted"]
    metric_value: float | None = Field(None, description="the headline metric of the run, null when it has none")
    duration_seconds: float | None = Field(None, description="wall time so far (running) or in all (finished)")


class RunCounts(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"total": 12, "completed": 9, "running": 1, "failed": 2}
    total: int
    completed: int
    running: int
    failed: int


class RunMetricPoint(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"run_number": 9, "execution_id": "e9...", "value": 0.89}
    run_number: int
    execution_id: str
    value: float
