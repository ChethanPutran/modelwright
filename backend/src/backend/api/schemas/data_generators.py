"""Data generators (D25, the Generators screen): kinds and verifiers with their form fields, saved generators,
previews, runs and reports.

The routes are in ``api/routes/data_generators.py``; the logic is ``core/features/data_generators`` and the kinds and
verifiers ``core/engines/data_generation``. The examples are a churn-like classification table.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.data_pipelines import DataPreview
from backend.core.engines.data_generation import DEFAULT_PREVIEW_ROWS, MAX_PREVIEW_ROWS, MAX_ROWS_PER_RUN

_DOCUMENT: dict[str, Any] = {
    "modality": "tabular",
    "kind": "tabular.classification",
    "settings": {
        "n_features": 8,
        "n_informative": 4,
        "n_redundant": 0,
        "n_classes": 2,
        "class_sep": 1.0,
        "flip_y": 0.01,
        "label_column": "label",
        "feature_prefix": "f",
    },
    "seed": 42,
    "verifiers": [
        {
            "id": "validity",
            "settings": {
                "drop_missing": True,
                "drop_non_finite": True,
                "text_column": "text",
                "min_text_length": 0,
                "max_text_length": 0,
            },
        },
        {"id": "dedup", "settings": {"columns": []}},
        {"id": "balance", "settings": {"label_column": "label", "max_class_share": 1.0}},
    ],
    "output": {"dataset_name": "churn-synthetic", "format": "csv", "default_rows": 10000, "mark_column": ""},
}
_FIELD = {"key": "n_classes", "label": "Classes", "type": "number", "default": 2, "min": 2, "max": 50}
_LIMITS = {
    "max_rows": MAX_ROWS_PER_RUN,
    "default_rows": 1000,
    "preview_rows": DEFAULT_PREVIEW_ROWS,
    "max_preview_rows": MAX_PREVIEW_ROWS,
}
_RUN = {
    "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
    "run_number": 12,
    "revision": 3,
    "status": "completed",
    "progress": 100.0,
    "message": "Wrote 9,812 of 9,812 rows",
    "error": None,
    "rows_requested": 10000,
    "rows_kept": 9812,
    "dataset_id": "a1b2c3d4e5f6",
    "dataset_name": "churn-synthetic",
    "dataset_version": "v2",
    "started_at": "2026-12-22T10:00:00Z",
    "ended_at": "2026-12-22T10:00:09Z",
    "cost": None,
}
_FUNNEL = {"generated": 10000, "kept": 9812, "dropped": {"dedup:duplicate": 188}}
_ESTIMATE = {
    "rows": 1000,
    "requests": 100,
    "input_tokens": 19500,
    "max_output_tokens": 800000,
    "max_cost": 16.078,
    "cost_cap": 5.0,
}


class GeneratorLimits(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _LIMITS
    max_rows: int
    default_rows: int
    preview_rows: int
    max_preview_rows: int


class GeneratorKindSpec(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "tabular.classification",
        "name": "Classification table",
        "modality": "tabular",
        "description": "Numeric features and a class label with a known, tunable difficulty.",
        "output": "table",
        "fields": [_FIELD],
        "advanced_fields": [],
        "available": True,
        "disabled_note": None,
        "default_document": _DOCUMENT,
        "limits": _LIMITS,
    }
    id: str
    name: str
    modality: str
    description: str
    output: Literal["table", "image_folder", "audio_folder"]
    fields: list[dict[str, Any]] = Field(description="form fields, as the data-pipeline step catalog gives them")
    advanced_fields: list[dict[str, Any]]
    available: bool
    disabled_note: str | None = Field(None)
    warning: str | None = Field(None, description="shown beside the kind, e.g. a model provider's terms")
    calls_model: bool = Field(False, description="costs money or GPU time per row; previews stay small")
    fits_model: bool = Field(False, description="learns from one of the project's tables first; previews stay small")
    default_document: dict[str, Any] | None = Field(None, description="the document of a new generator of this kind")
    limits: GeneratorLimits


class VerifierSpec(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "dedup",
        "name": "Duplicates",
        "description": "Drops rows equal to an earlier one.",
        "modalities": ["image", "tabular", "text", "timeseries"],
        "default_for": ["image", "tabular", "text", "timeseries"],
        "fields": [{"key": "columns", "label": "Compare columns", "type": "tags", "default": []}],
    }
    id: str
    name: str
    description: str
    modalities: list[str]
    default_for: list[str]
    fields: list[dict[str, Any]]


class GeneratorRun(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _RUN
    execution_id: str
    run_number: int | None = Field(None)
    revision: int | None = Field(None, description="the generator revision the run used")
    status: str
    progress: float | None = Field(None)
    message: str | None = Field(None)
    error: str | None = Field(None)
    rows_requested: int | None = Field(None)
    rows_kept: int | None = Field(None, description="rows written after the verifiers")
    dataset_id: str | None = Field(None)
    dataset_name: str | None = Field(None)
    dataset_version: str | None = Field(None)
    started_at: datetime | None = Field(None)
    ended_at: datetime | None = Field(None)
    cost: float | None = Field(None, description="what the run's model calls cost; null for kinds that call none")


class DataGeneratorSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "dg_4f1a9c2b7e10",
        "name": "churn-synthetic",
        "modality": "tabular",
        "kind": "tabular.classification",
        "revision": 3,
        "updated_at": "2026-12-22T09:58:00Z",
        "updated_by": None,
        "last_run": _RUN,
    }
    id: str
    name: str
    modality: str | None = Field(None)
    kind: str | None = Field(None)
    revision: int
    updated_at: datetime
    updated_by: dict[str, Any] | None = Field(None)
    last_run: GeneratorRun | None = Field(None)


class GeneratorUser(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "data_pipeline",
        "id": "dp_9a0b1c2d3e4f",
        "name": "churn-prep",
        "revision": 3,
    }
    kind: Literal["data_pipeline"]
    id: str
    name: str
    revision: int = Field(description="the revision its generator step pins; 0 follows the latest")


class DataGenerator(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "dg_4f1a9c2b7e10",
        "name": "churn-synthetic",
        "revision": 3,
        "document": _DOCUMENT,
        "created_at": "2026-12-21T16:00:00Z",
        "updated_at": "2026-12-22T09:58:00Z",
        "updated_by": None,
        "used_by": [GeneratorUser.EXAMPLE],
        "latest_dataset_id": "a1b2c3d4e5f6",
    }
    id: str
    name: str
    revision: int
    document: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    updated_by: dict[str, Any] | None = Field(None)
    used_by: list[GeneratorUser]
    latest_dataset_id: str | None = Field(None)


class DataGeneratorWrite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "churn-synthetic", "document": _DOCUMENT, "base_revision": 3}
    name: str = Field(min_length=1, max_length=120)
    document: dict[str, Any] = Field(description="a kind's default_document, edited")
    base_revision: int | None = Field(None, description="the revision edited; required to update")


class GeneratorPreviewRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"document": _DOCUMENT, "rows": 20}
    document: dict[str, Any] | None = Field(
        None, description="the editor's document, saved or not; null: the saved one"
    )
    rows: int = Field(DEFAULT_PREVIEW_ROWS, ge=1, le=MAX_PREVIEW_ROWS)


class GeneratorFunnel(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _FUNNEL
    generated: int
    kept: int
    dropped: dict[str, int] = Field(description="'verifier:reason' -> rows dropped")


class GeneratorPreview(DataPreview):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        **DataPreview.EXAMPLE,
        "node_id": "generate",
        "funnel": {"generated": 20, "kept": 19, "dropped": {"dedup:duplicate": 1}},
        "verifier_metrics": {"balance": {"label_counts": {"0": 10, "1": 9}}},
        "saved": True,
    }
    funnel: GeneratorFunnel | None = Field(None, description="null when the preview failed")
    verifier_metrics: dict[str, Any]
    generation: dict[str, Any] | None = Field(
        None, description="kinds that call a model: requests, cached, tokens, cost and why it stopped"
    )
    saved: bool = Field(description="whether the previewed document is the saved one")


class GeneratorRunRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"rows": 10000, "dataset_name": "churn-synthetic", "revision": None}
    rows: int | None = Field(None, ge=1, le=MAX_ROWS_PER_RUN, description="null: the document's default_rows")
    dataset_name: str | None = Field(
        None, max_length=120, description="null: the document's, else the generator's name"
    )
    revision: int | None = Field(None, ge=1, description="null: the latest saved revision")
    cost_cap: float | None = Field(
        None,
        ge=0,
        le=100_000,
        description="for kinds that call a model: this run's cap ($); null keeps the generator's",
    )


class GeneratorEstimate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _ESTIMATE
    rows: int
    requests: int = Field(description="model requests the run will make (more if answers come back short)")
    input_tokens: int = Field(description="estimated prompt tokens")
    max_output_tokens: int = Field(description="every answer at its max tokens: the worst case")
    max_cost: float = Field(description="the most the run can cost before its cap; the cap stops it earlier")
    cost_cap: float | None = Field(None, description="the generator's cost cap; null for none")


_UTILITY: dict[str, Any] = {
    "task": "classification",
    "target": "label",
    "metric": "macro_f1",
    "test_rows": 1500,
    "features": ["f0", "f1", "f2", "f3"],
    "models": {
        "synthetic": {"train_rows": 9812, "accuracy": 0.81, "macro_f1": 0.8},
        "real": {"train_rows": 3500, "accuracy": 0.86, "macro_f1": 0.85},
        "real_plus_synthetic": {"train_rows": 13312, "accuracy": 0.88, "macro_f1": 0.87},
    },
    "dataset_id": "ds_churn_real",
    "dataset_name": "churn",
    "evaluated_at": "2026-12-22T10:30:00Z",
}


class UtilityRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"dataset_id": "ds_churn_real", "target": "label", "task": "auto", "test_share": 0.3}
    dataset_id: str = Field(min_length=1, description="a real dataset of this project; a share of it is the test set")
    target: str = Field(min_length=1, max_length=200, description="the column to predict, in both datasets")
    task: Literal["auto", "classification", "regression"] = "auto"
    test_share: float = Field(0.3, ge=0.1, le=0.5, description="share of the real rows held out as the test set")


class UtilityResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _UTILITY
    task: Literal["classification", "regression"]
    target: str
    metric: str = Field(description="the headline score: macro_f1 (classification) or r2 (regression)")
    test_rows: int
    features: list[str]
    models: dict[str, dict[str, Any]] = Field(
        description="synthetic, real and real_plus_synthetic: train_rows and scores (accuracy and macro_f1, or r2 and "
        "mae), or an error when one could not be trained"
    )
    dataset_id: str
    dataset_name: str | None = None
    evaluated_at: datetime


class SpotCheckRow(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"key": "3f9a0c1d2b4e5f60", "excluded": False, "fields": {"f0": 0.41, "label": 1}}
    key: str = Field(description="the row's key (keys.row_key); exclusions list keys")
    excluded: bool = Field(description="whether the generator already excludes this row")
    fields: dict[str, Any]


class SpotCheckSample(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "rows": [SpotCheckRow.EXAMPLE],
        "total": 9812,
        "columns": ["f0", "label"],
        "seed": 0,
    }
    rows: list[SpotCheckRow]
    total: int = Field(description="rows in the run's dataset")
    columns: list[str]
    seed: int


class ExclusionsUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"keys": ["3f9a0c1d2b4e5f60"], "base_revision": 3, "remove": False}
    keys: list[Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]] = Field(
        default_factory=list, max_length=1000, description="row keys from a spot-check sample"
    )
    base_revision: int = Field(ge=1, description="the revision you saw; 409 when it is no longer the latest")
    remove: bool = Field(False, description="remove the keys instead of adding them; with no keys, clear the list")


class GenerationReport(GeneratorRun):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        **_RUN,
        "kind": "tabular.classification",
        "seed": 42,
        "funnel": _FUNNEL,
        "verifier_metrics": {"balance": {"label_counts": {"0": 4911, "1": 4901}}},
        "splits": {},
        "schema": [{"name": "label", "role": "label", "dtype": "int64", "shape": []}],
        "utility": _UTILITY,
        "exclusions": 0,
    }
    kind: str | None = Field(None)
    seed: int | None = Field(None)
    funnel: GeneratorFunnel | None = Field(None)
    verifier_metrics: dict[str, Any]
    generation: dict[str, Any] | None = Field(
        None, description="kinds that call a model: requests, cached, tokens, cost, cost_cap and why it stopped"
    )
    splits: dict[str, int]
    schema_: list[dict[str, Any]] = Field(alias="schema")
    utility: UtilityResult | None = Field(None, description="the last utility evaluation of this run; null before one")
    exclusions: int = Field(0, description="rows the generator excludes (marked bad in spot checks)")


class GeneratorRevision(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"revision": 3, "name": "churn-synthetic", "saved_at": "2026-12-22T09:58:00Z"}
    revision: int
    name: str
    saved_at: datetime
