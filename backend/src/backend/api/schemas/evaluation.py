"""Request and response models of the evaluation routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import fundus_tile


class ConfusionMatrix(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "labels": ["No DR", "Mild", "Moderate", "Severe", "Proliferative"],
        "matrix": [[402, 12, 4, 0, 0], [9, 88, 11, 1, 0], [3, 10, 171, 7, 1], [0, 1, 9, 52, 4], [0, 0, 2, 9, 33]],
    }
    labels: list[str] = Field(description="class names, row/column order")
    matrix: list[list[int]] = Field(description="rows: true class, columns: predicted")
    short_labels: list[str] | None = Field(
        None, description="abbreviated class names for narrow matrix headers (e.g. 'Prolif.'), same order as labels"
    )
    column_labels: list[str] | None = Field(
        None, description="still shorter names for the column headers when the columns are narrow (e.g. 'Mod.')"
    )


class EvaluationMetricTile(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "calibration_error",
        "label": "Calibration error",
        "value": 0.041,
        "unit": None,
        "context": None,
        "delta": -0.008,
        "higher_is_better": False,
    }
    key: str = Field(description="accuracy | macro_f1 | quadratic_kappa | calibration_error | latency_ms | ...")
    label: str = Field(description="display label from the backend")
    value: float
    unit: str | None = Field(None, description="e.g. 'ms'")
    context: str | None = Field(None, description="e.g. 'int8 CPU'")
    delta: float | None = Field(None, description="value minus baseline")
    higher_is_better: bool
    decimals: int = Field(3, description="decimals shown for the value and its delta (backend chooses per metric)")


# The Evaluation design's mistake thumbnails: a fundus with the optic disc a little further right in each.
def _mistake_thumb(index: int) -> str:
    return fundus_tile(92, 70, 0.45 + index * 0.05, [("#F2D3A8", 0, 11), ("#B5735A", 12, 60), ("#1D1D1F", 61, 100)])


class EvaluationMistake(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "sample_id": "412",
        "file": "proliferative/img_0412.jpg",
        "true_class": "Proliferative",
        "predicted_class": "Severe",
        "confidence": 0.62,
        "image_url": "/api/v1/evaluation/reports/e3c1a7b2-0d4e-4f61-b1a8-6f0e2d3c4b5a/samples/412/image",
    }
    sample_id: str
    file: str | None = Field(None, description="relative path within the dataset")
    true_class: str
    predicted_class: str
    confidence: float = Field(description="probability of the predicted class")
    image_url: str | None = Field(
        None, description="path of the thumbnail endpoint, or an inline data: URL (the contract preview's examples)"
    )


class TextOutput(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "input": "3 March 2024",
        "expected": ["2024-03-03"],
        "output": "2024-03-03",
        "correct": True,
    }
    input: str = Field(description="what the model was given: a text, or an image's name with its question")
    expected: list[str] = Field(description="the right answers; empty when there is none, as for a free continuation")
    output: str = Field(description="what the model wrote")
    correct: bool | None = Field(None, description="whether the output is one of the expected answers")


class EvaluationReport(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "summary": {
            "report_id": "e3c1a7b2-0d4e-4f61-b1a8-6f0e2d3c4b5a",
            "model_uri": "/app/var/models/optimization/11",
            "model_name": "retina-classifier",
            "model_version": 3,
            "dataset_uri": "/app/var/data/processed/11",
            "dataset_name": "fundus-2025-clean",
            "split": "test",
            "samples": 828,
            "sample_unit": "images",
            "task": "classification",
            "headline": {"accuracy": 0.903, "macro_f1": 0.844},
            "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
            "node_id": "evaluate",
            "run_number": 11,
            "created_at": "2026-12-14T16:20:00Z",
        },
        "baseline": {
            "report_id": "a91d0c4e-2b7f-4e13-9c5d-3e8f1a2b6c70",
            "model_uri": "/app/var/models/training/9",
            "model_name": "retina-classifier",
            "model_version": 2,
            "dataset_uri": "/app/var/data/processed/11",
            "dataset_name": "fundus-2025-clean",
            "split": "test",
            "samples": 828,
            "sample_unit": "images",
            "task": "classification",
            "headline": {"accuracy": 0.882, "macro_f1": 0.81},
            "execution_id": "2c4d6e8f-1a3b-4c5d-8e9f-0a1b2c3d4e5f",
            "run_number": 9,
            "created_at": "2026-12-10T11:05:00Z",
        },
        "tiles": [
            {"key": "accuracy", "label": "Accuracy", "value": 0.903, "delta": 0.021, "higher_is_better": True},
            {"key": "macro_f1", "label": "Macro F1", "value": 0.844, "delta": 0.034, "higher_is_better": True},
            {
                "key": "quadratic_kappa",
                "label": "Quadratic kappa",
                "value": 0.91,
                "delta": 0.02,
                "higher_is_better": True,
                "decimals": 2,
            },
            {
                "key": "calibration_error",
                "label": "Calibration error",
                "value": 0.041,
                "unit": None,
                "context": None,
                "delta": -0.008,
                "higher_is_better": False,
            },
            {
                "key": "latency_ms",
                "label": "Latency",
                "value": 38,
                "unit": "ms",
                "context": "int8 CPU",
                "delta": 3,
                "higher_is_better": False,
                "decimals": 0,
            },
        ],
        "per_class": [
            {"name": "No DR", "support": 418, "precision": 0.97, "recall": 0.96, "f1": 0.97},
            {"name": "Mild", "support": 109, "precision": 0.79, "recall": 0.81, "f1": 0.8},
            {"name": "Moderate", "support": 192, "precision": 0.87, "recall": 0.89, "f1": 0.88},
            {"name": "Severe", "support": 66, "precision": 0.75, "recall": 0.79, "f1": 0.77},
            {"name": "Proliferative", "support": 44, "precision": 0.87, "recall": 0.75, "f1": 0.8},
        ],
        "insights": ["Lowest recall: Proliferative, mostly predicted as Severe."],
        "confusion_matrix": {
            "labels": ["No DR", "Mild", "Moderate", "Severe", "Proliferative"],
            "matrix": [[402, 12, 4, 0, 0], [9, 88, 11, 1, 0], [3, 10, 171, 7, 1], [0, 1, 9, 52, 4], [0, 0, 2, 9, 33]],
            "short_labels": ["No DR", "Mild", "Moderate", "Severe", "Prolif."],
        },
        "slices": [
            {
                "name": "Camera: Topcon",
                "samples": 512,
                "metrics": {"accuracy": 0.921, "macro_f1": 0.861},
                "delta_vs_overall": {"accuracy": 0.018, "macro_f1": 0.017},
                "status": "meets_target",
            },
            {
                "name": "Camera: Canon",
                "samples": 316,
                "metrics": {"accuracy": 0.873, "macro_f1": 0.809},
                "delta_vs_overall": {"accuracy": -0.03, "macro_f1": -0.035},
                "status": "below_target",
            },
            {
                "name": "Image quality: low",
                "samples": 97,
                "metrics": {"accuracy": 0.804, "macro_f1": 0.742},
                "delta_vs_overall": {"accuracy": -0.099, "macro_f1": -0.102},
                "status": "below_target",
            },
            {
                "name": "Age 60+",
                "samples": 241,
                "metrics": {"accuracy": 0.896, "macro_f1": 0.835},
                "delta_vs_overall": {"accuracy": -0.007, "macro_f1": -0.009},
                "status": "meets_target",
            },
        ],
        "mistakes_preview": [
            {
                "sample_id": "412",
                "file": "proliferative/img_0412.jpg",
                "true_class": "Proliferative",
                "predicted_class": "Severe",
                "confidence": 0.62,
                "image_url": _mistake_thumb(0),
            },
            {
                "sample_id": "88",
                "file": "mild/img_0088.jpg",
                "true_class": "Mild",
                "predicted_class": "No DR",
                "confidence": 0.71,
                "image_url": _mistake_thumb(1),
            },
            {
                "sample_id": "301",
                "file": "severe/img_0301.jpg",
                "true_class": "Severe",
                "predicted_class": "Moderate",
                "confidence": 0.55,
                "image_url": _mistake_thumb(2),
            },
            {
                "sample_id": "157",
                "file": "moderate/img_0157.jpg",
                "true_class": "Moderate",
                "predicted_class": "Mild",
                "confidence": 0.58,
                "image_url": _mistake_thumb(3),
            },
        ],
        "mistakes_total": 80,
        "leakage_check": {"status": "passed", "method": "perceptual hash, Hamming distance <= 4", "duplicates": 0},
        "report_uri": "/app/var/data/reports/e3c1a7b2-0d4e-4f61-b1a8-6f0e2d3c4b5a.json",
    }
    summary: EvaluationReportSummary
    baseline: EvaluationReportSummary | None = Field(None, description="set when compare_to was given")
    tiles: list[EvaluationMetricTile]
    per_class: list[PerClassMetrics] = Field(description="classifiers only")
    insights: list[str] = Field(
        description="backend-written notes, e.g. 'Lowest recall: Proliferative, mostly predicted as Severe.'"
    )
    confusion_matrix: ConfusionMatrix | None = Field(None)
    text_outputs: list[TextOutput] = Field(
        default_factory=list, description="text models only: a few answers beside the expected ones"
    )
    slices: list[EvaluationSlice]
    mistakes_preview: list[EvaluationMistake] = Field(description="first 4")
    mistakes_total: int
    leakage_check: LeakageCheck
    report_uri: str = Field(description="stored JSON path (for Artifacts)")


class EvaluationReportSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "report_id": "e3c1a7b2-0d4e-4f61-b1a8-6f0e2d3c4b5a",
        "model_uri": "/app/var/models/optimization/11",
        "model_name": "retina-classifier",
        "model_version": 3,
        "dataset_uri": "/app/var/data/processed/11",
        "dataset_name": "fundus-2025-clean",
        "split": "test",
        "samples": 828,
        "task": "classification",
        "headline": {"accuracy": 0.903, "macro_f1": 0.844},
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "node_id": "evaluate",
        "run_number": 11,
        "created_at": "2026-12-14T16:20:00Z",
    }
    report_id: str = Field(description="evaluation job id")
    model_uri: str
    model_name: str | None = Field(None)
    model_version: int | None = Field(None)
    dataset_uri: str
    dataset_name: str = Field(description="for a policy, the environment it was played in")
    split: Literal["test", "validation", "all"]
    samples: int
    sample_unit: str | None = Field(None, description="what a sample is, plural: 'images', 'rows', 'documents'")
    task: Literal[
        "classification", "regression", "language_model", "policy", "text_generation", "ranking", "detection", "segmentation", "image_generation",
        "benchmark"
    ]
    headline: dict[str, float] = Field(description="accuracy/macro_f1, rmse/r2, perplexity or success_rate/mean_return")
    headline_labels: dict[str, str] = Field(
        default_factory=dict, description="display name of each headline metric ('RMSE', 'R²')"
    )
    execution_id: str
    node_id: str | None = Field(None, description="the evaluation step's id in the run (its Logs link)")
    run_number: int | None = Field(None)
    created_at: datetime


class EvaluationSlice(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "Camera: Canon",
        "samples": 316,
        "metrics": {"accuracy": 0.873, "macro_f1": 0.809},
        "delta_vs_overall": {"accuracy": -0.03, "macro_f1": -0.035},
        "status": "below_target",
    }
    name: str = Field(description="e.g. 'Camera: Canon'; for a policy a condition, e.g. 'Changed light'")
    samples: int
    metrics: dict[str, float] = Field(description="accuracy, macro_f1, ...")
    delta_vs_overall: dict[str, float] = Field(description="same keys, slice minus overall")
    status: Literal["meets_target", "below_target"] | None = Field(None, description="None when no target is set")


class LeakageCheck(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "status": "passed",
        "method": "perceptual hash, Hamming distance <= 4",
        "duplicates": 0,
    }
    status: Literal["passed", "failed", "not_run"]
    method: str = Field(description="e.g. 'perceptual hash, Hamming distance <= 4'")
    duplicates: int = Field(description="test samples near-duplicate to a training sample")
    exact: int = Field(0, description="of those, identical to a training sample")
    near: int = Field(0, description="of those, near-duplicates (not identical)")
    shared_groups: int = Field(0, description="group values (patient, subject) present in both training and test")
    examples: list[str] = Field(default_factory=list, description="a few test samples that leak")


class PerClassMetrics(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "Proliferative",
        "support": 44,
        "precision": 0.87,
        "recall": 0.75,
        "f1": 0.8,
    }
    name: str
    support: int
    precision: float
    recall: float
    f1: float
