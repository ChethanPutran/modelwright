"""Request and response models of the batch inference routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


class BatchClassCount(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"label": "Proliferative", "short_label": "Prolif.", "count": 85}
    label: str
    short_label: str | None = Field(None, description="abbreviated class name for chart axes, e.g. 'Prolif.'")
    count: int


class RenameBatchJobRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "clinic-b march rescoring"}
    name: str = Field(min_length=1, max_length=120, description="the name the Batch screen shows for the job")


class BatchInferenceSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "job_id": "0412c3d4-5e6f-4a1b-8c9d-0e1f2a3b4c5d",
        "name": "batch-0412",
        "status": "running",
        "model_uri": "/app/var/models/optimization/11",
        "model_name": "retina-classifier",
        "model_version": 3,
        "dataset_uri": "/app/var/data/uploads/fundus-2025-unlabelled",
        "dataset_name": "fundus-2025-unlabelled",
        "batch_size": 64,
        "runtime_label": "CPU, int8",
        "unit": "images",
        "processed": 2122,
        "total": 3120,
        "progress": 68,
        "rows_per_second": 41,
        "eta_seconds": 25,
        "failed_inputs": 3,
        "failed_reason": "unreadable files, skipped",
        "class_counts": [
            {"label": "No DR", "short_label": None, "count": 1084},
            {"label": "Mild", "short_label": None, "count": 297},
            {"label": "Moderate", "short_label": None, "count": 501},
            {"label": "Severe", "short_label": None, "count": 152},
            {"label": "Proliferative", "short_label": "Prolif.", "count": 85},
        ],
        "low_confidence_threshold": 0.6,
        "low_confidence_rows": 214,
        "predictions_uri": "/app/var/data/predictions/0412/predictions.jsonl",
        "error": None,
        "created_at": "2026-12-18T10:20:00Z",
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "node_id": "batch",
    }
    job_id: str
    name: str = Field(description="short job name, e.g. 'batch-0412'")
    status: Literal["pending", "running", "paused", "completed", "failed", "cancelled", "interrupted"]
    model_uri: str
    model_name: str | None = Field(None)
    model_version: int | None = Field(None)
    dataset_uri: str
    dataset_name: str
    batch_size: int
    runtime_label: str | None = Field(None, description="e.g. 'CPU, int8'")
    unit: Literal["images", "rows", "prompts"]
    processed: int
    total: int | None = Field(None, description="inputs to process; None while a running job has not reported it")
    progress: float = Field(description="0..100")
    rows_per_second: float | None = Field(None)
    eta_seconds: float | None = Field(None)
    failed_inputs: int
    failed_reason: str | None = Field(None, description="e.g. 'unreadable files, skipped'")
    class_counts: list[BatchClassCount] = Field(
        description="predictions per class in class order; empty for regression and LMs"
    )
    low_confidence_threshold: float | None = Field(None)
    low_confidence_rows: int
    predictions_uri: str | None = Field(None)
    error: str | None = Field(None)
    created_at: datetime
    execution_id: str | None = Field(None, description="the run whose batch inference step this is (its Logs link)")
    node_id: str | None = Field(None, description="that step's id in the run")


class BatchPrediction(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "img_00003.jpg",
        "predicted": "Mild",
        "confidence": 0.54,
        "top_k": [{"Mild": 0.54}, {"No DR": 0.31}],
        "completion": None,
    }
    key: str = Field(description="file name or row index")
    predicted: str | float | None = Field(None, description="top class or value; None for LMs")
    confidence: float | None = Field(None)
    top_k: list[dict[str, float]] | None = Field(None)
    completion: str | None = Field(None, description="language models")


class BatchJobListItem(Contract):
    """A row of the batch jobs list pane."""

    EXAMPLE: ClassVar[dict[str, Any]] = {
        "job_id": "0412c3d4-5e6f-4a1b-8c9d-0e1f2a3b4c5d",
        "name": "batch-0412",
        "dataset_name": "fundus-2025-unlabelled",
        "status": "running",
        "progress": 68,
        "rows_written": 2119,
        "error_summary": None,
        "created_at": "2026-12-18T10:20:00Z",
    }
    job_id: str
    name: str = Field(description="short job name, e.g. 'batch-0412'")
    dataset_name: str
    status: Literal["pending", "running", "paused", "completed", "failed", "cancelled", "interrupted"]
    progress: float = Field(description="0..100")
    rows_written: int = Field(description="rows in predictions.jsonl so far ('Completed · 1,204 rows')")
    error_summary: str | None = Field(None, description="short reason of a failed job, e.g. 'model not found'")
    created_at: datetime


BATCH_JOBS_EXAMPLE: dict[str, Any] = {
    "items": [
        BatchJobListItem.EXAMPLE,
        {
            "job_id": "0398a1b2-3c4d-4e5f-9a6b-7c8d9e0f1a2b",
            "name": "batch-0398",
            "dataset_name": "clinic-b-march",
            "status": "completed",
            "progress": 100,
            "rows_written": 1204,
            "error_summary": None,
            "created_at": "2026-12-17T15:02:00Z",
        },
        {
            "job_id": "0371f0e1-d2c3-4b4a-8596-a7b8c9d0e1f2",
            "name": "batch-0371",
            "dataset_name": "fundus-2024-holdout",
            "status": "completed",
            "progress": 100,
            "rows_written": 828,
            "error_summary": None,
            "created_at": "2026-12-15T09:30:00Z",
        },
        {
            "job_id": "0355e4d3-c2b1-4a09-8f7e-6d5c4b3a2918",
            "name": "batch-0355",
            "dataset_name": "clinic-b-feb",
            "status": "failed",
            "progress": 0,
            "rows_written": 0,
            "error_summary": "model not found",
            "created_at": "2026-12-12T11:45:00Z",
        },
    ],
    "next_cursor": None,
}


BATCH_PREDICTIONS_EXAMPLE: dict[str, Any] = {
    "items": [
        {"key": f"img_0000{i + 1}.jpg", "predicted": p, "confidence": c, "top_k": None, "completion": None}
        for i, (p, c) in enumerate(
            [
                ("No DR", 0.97),
                ("Moderate", 0.81),
                ("Mild", 0.54),
                ("No DR", 0.92),
                ("Severe", 0.68),
                ("Moderate", 0.77),
                ("Proliferative", 0.58),
            ]
        )
    ],
    "next_cursor": "7",
}
