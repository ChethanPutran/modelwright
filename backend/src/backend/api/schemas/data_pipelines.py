"""Data pipelines (d21 "DataPipeline"): documents of data steps, their step catalog, sampled previews and builds.

The routes are in ``api/routes/data_pipelines.py``; the logic is ``core/features/data_pipelines``. The examples are the design's
fundus-prep pipeline, with settings that the real steps accept.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import fundus_tile
from backend.api.schemas.pipelines import PipelineDiagnostic, PipelineDocEdge
from backend.core.features.data_pipelines.config import DEFAULT_SAMPLE_ROWS, MAX_SAMPLE_ROWS


class DataColumnStats(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "label",
        "kind": "categorical",
        "counts": {"Mild": 41},
        "min": None,
        "max": None,
        "mean": None,
        "missing": 0,
    }
    name: str
    kind: Literal["numeric", "categorical", "image", "text"]
    counts: dict[str, int] | None = Field(None)
    min: float | None = Field(None)
    max: float | None = Field(None)
    mean: float | None = Field(None)
    missing: int | None = Field(None)


class DataNodeStats(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "rows_in": 8412,
        "rows_out": 8276,
        "delta": -136,
        "outputs": None,
        "cached_at": "2026-12-18T10:09:00Z",
    }
    rows_in: int | None = Field(None)
    rows_out: int | None = Field(None)
    delta: int | None = Field(None)
    outputs: str | None = Field(None, description="display text for non-row outputs ('3 splits')")
    metrics: dict[str, Any] | None = Field(
        None, description="step-specific figures: a generator step's generator, revision, seed and verifier funnel"
    )
    cached_at: datetime | None = Field(None)


# The DataPipeline design's sample tiles: fundus photos in eight skin tones; augmented copies are turned a little.
_SAMPLE_TONES = ["#C98A6B", "#B5735A", "#D49A7A", "#A86B52", "#C27E60", "#B8805F", "#CF9470", "#AD7056"]


def _sample_thumb(index: int) -> str:
    bands = [("#F2D3A8", 0, 12), (_SAMPLE_TONES[index], 13, 62), ("#1D1D1F", 63, 100)]
    return fundus_tile(92, 70, 0.40 + (index % 3) * 0.10, bands, (index * 3) % 15 if index % 2 else 0)


# The Augment step's cached preview as the DataPipeline design shows it: 8 of 200 sampled rows, originals and
# augmented copies in turn, and the class-balance warning.
_FUNDUS_PREVIEW: dict[str, Any] = {
    "preview_id": "pv_71",
    "node_id": "aug",
    "sampled_rows": 200,
    "samples": [
        {
            "id": "s1",
            "label": "original",
            "before_file": "s1_before.png",
            "after_file": "s1_after.png",
            "thumbnail_url": _sample_thumb(0),
            "fields": {"label": "No DR"},
        },
        {
            "id": "s2",
            "label": "augmented",
            "before_file": "s2_before.png",
            "after_file": "s2_after.png",
            "thumbnail_url": _sample_thumb(1),
            "fields": {"label": "No DR"},
        },
        {
            "id": "s3",
            "label": "original",
            "before_file": "s3_before.png",
            "after_file": "s3_after.png",
            "thumbnail_url": _sample_thumb(2),
            "fields": {"label": "Mild"},
        },
        {
            "id": "s4",
            "label": "augmented",
            "before_file": "s4_before.png",
            "after_file": "s4_after.png",
            "thumbnail_url": _sample_thumb(3),
            "fields": {"label": "Mild"},
        },
        {
            "id": "s5",
            "label": "original",
            "before_file": "s5_before.png",
            "after_file": "s5_after.png",
            "thumbnail_url": _sample_thumb(4),
            "fields": {"label": "Moderate"},
        },
        {
            "id": "s6",
            "label": "augmented",
            "before_file": "s6_before.png",
            "after_file": "s6_after.png",
            "thumbnail_url": _sample_thumb(5),
            "fields": {"label": "Moderate"},
        },
        {
            "id": "s7",
            "label": "original",
            "before_file": "s7_before.png",
            "after_file": "s7_after.png",
            "thumbnail_url": _sample_thumb(6),
            "fields": {"label": "Severe"},
        },
        {
            "id": "s8",
            "label": "augmented",
            "before_file": "s8_before.png",
            "after_file": "s8_after.png",
            "thumbnail_url": _sample_thumb(7),
            "fields": {"label": "Severe"},
        },
    ],
    "schema": [
        {"name": "image", "role": "input", "dtype": "float32", "shape": [3, 224, 224]},
        {"name": "file", "role": "other", "dtype": "string", "shape": []},
        {"name": "label", "role": "label", "dtype": "string", "shape": []},
        {"name": "split", "role": "other", "dtype": "string", "shape": []},
    ],
    "stats": [
        {"name": "image", "kind": "image", "missing": 0},
        {
            "name": "label",
            "kind": "categorical",
            "counts": {"No DR": 120, "Moderate": 33, "Mild": 27, "Severe": 16, "Proliferative": 4},
            "missing": 0,
        },
        {"name": "split", "kind": "categorical", "counts": {"train": 160, "validation": 20, "test": 20}, "missing": 0},
    ],
    "node_stats": {
        "aug": {"rows_in": 200, "rows_out": 520, "delta": 320, "outputs": None, "cached_at": "2026-12-18T10:09:00Z"}
    },
    "diagnostics": [
        {
            "node_id": "aug",
            "severity": "warning",
            "message": 'Class "Proliferative" has 4 rows here against 120 of "No DR". '
            "Consider collecting more, or stratifying the Split step.",
            "field": None,
        }
    ],
}


class DataPipeline(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "dp_fundus_prep",
        "name": "fundus-prep",
        "revision": 5,
        "document": {
            "nodes": [
                {
                    "id": "src",
                    "step": "image_folder",
                    "title": "Image folder",
                    "summary": "data/fundus-2025",
                    "settings": {"path": "data/fundus-2025"},
                    "position": {"x": 20, "y": 60},
                },
                {
                    "id": "clean",
                    "step": "remove_bad_files",
                    "title": "Remove bad files",
                    "summary": "corrupt · duplicates",
                    "settings": {"corrupt": True, "duplicates": True},
                    "position": {"x": 190, "y": 60},
                },
                {
                    "id": "label",
                    "step": "labels_from_csv",
                    "title": "Labels from CSV",
                    "summary": "labels.csv · grade",
                    "settings": {"file": "labels.csv", "column": "grade"},
                    "position": {"x": 190, "y": 220},
                },
                {
                    "id": "resize",
                    "step": "resize_normalise",
                    "title": "Resize + normalise",
                    "summary": "224 × 224 · ImageNet",
                    "settings": {"size": 224, "normalise": "imagenet"},
                    "position": {"x": 360, "y": 140},
                },
                {
                    "id": "split",
                    "step": "split",
                    "title": "Split",
                    "summary": "80 / 10 / 10 · stratified",
                    "settings": {"train": 0.8, "validation": 0.1, "test": 0.1, "stratified": True},
                    "position": {"x": 530, "y": 140},
                },
                {
                    "id": "aug",
                    "step": "augment",
                    "title": "Augment",
                    "summary": "flip · rotate · jitter · ×2",
                    "settings": {
                        "apply_to": "train",
                        "hflip_p": 0.5,
                        "rotation_degrees": 15,
                        "colour_jitter": "brightness 0.2 · contrast 0.2",
                        "copies": 2,
                    },
                    "position": {"x": 530, "y": 300},
                },
                {
                    "id": "out",
                    "step": "write_dataset",
                    "title": "Write dataset",
                    "summary": "fundus-2025-clean",
                    "settings": {"dataset": "fundus-2025-clean", "format": "image_folder"},
                    "position": {"x": 700, "y": 220},
                },
            ],
            "edges": [
                {"source": "src", "target": "clean"},
                {"source": "src", "target": "label"},
                {"source": "clean", "target": "resize"},
                {"source": "label", "target": "resize"},
                {"source": "resize", "target": "split"},
                {"source": "split", "target": "aug"},
                {"source": "split", "target": "out"},
                {"source": "aug", "target": "out"},
            ],
        },
        "node_stats": {
            "src": {
                "rows_in": None,
                "rows_out": 8412,
                "delta": None,
                "outputs": None,
                "cached_at": "2026-12-18T06:09:00Z",
            },
            "clean": {
                "rows_in": 8412,
                "rows_out": 8276,
                "delta": -136,
                "outputs": None,
                "cached_at": "2026-12-18T06:09:00Z",
            },
            "label": {
                "rows_in": 8412,
                "rows_out": 8276,
                "delta": None,
                "outputs": None,
                "cached_at": "2026-12-18T06:09:00Z",
            },
            "resize": {
                "rows_in": 8276,
                "rows_out": 8276,
                "delta": None,
                "outputs": None,
                "cached_at": "2026-12-18T06:09:00Z",
            },
            "split": {
                "rows_in": 8276,
                "rows_out": 8276,
                "delta": None,
                "outputs": "3 splits",
                "cached_at": "2026-12-18T06:09:00Z",
            },
            "aug": {
                "rows_in": 6620,
                "rows_out": 19860,
                "delta": 13240,
                "outputs": None,
                "cached_at": "2026-12-18T06:09:00Z",
            },
            "out": {
                "rows_in": 19860,
                "rows_out": None,
                "delta": None,
                "outputs": "Image folder",
                "cached_at": None,
            },
        },
        "latest_preview": _FUNDUS_PREVIEW,
        "updated_at": "2026-12-18T05:55:00Z",
    }
    id: str
    name: str
    revision: int
    document: DataPipelineDocument
    node_stats: dict[str, DataNodeStats]
    latest_preview: DataPreview | None = Field(
        None, description="the last preview run on this pipeline (cached), shown under the graph until a new one runs"
    )
    updated_at: datetime


class DataPipelineDocument(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"framework": "python", "nodes": [], "edges": []}
    framework: str = Field(
        "python", description="what the table steps run on: a value of GET /data-pipelines/frameworks (python, pandas, polars, spark)"
    )
    fuse: bool = Field(
        False,
        description="builds run consecutive steps of the framework as one plan (frameworks with 'fuses'; Spark): "
        "rows enter it once, and the steps before the last of each run show no row counts",
    )
    nodes: list[DataPipelineNode]
    edges: list[PipelineDocEdge]


class DataPipelineNode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "src",
        "step": "image_folder",
        "title": "Image folder",
        "summary": "data/fundus-2025",
        "settings": {"path": "data/fundus-2025"},
        "position": {"x": 20, "y": 60},
    }
    id: str
    step: str = Field(description="DataStepSpec.id")
    title: str
    summary: str | None = Field(None, description="one line under the title on the graph, from the settings")
    settings: dict[str, Any]
    position: dict[str, float]


class DataPipelineSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "dp_fundus_prep",
        "name": "fundus-prep",
        "output_dataset_name": "fundus-2025-clean",
        "revision": 5,
        "updated_at": "2026-12-18T09:55:00Z",
    }
    id: str
    name: str
    output_dataset_name: str
    revision: int
    updated_at: datetime


class DataPipelineWrite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "fundus-prep",
        "document": {"nodes": [], "edges": []},
        "base_revision": 5,
    }
    name: str
    document: DataPipelineDocument
    base_revision: int | None = Field(None, description="required on PUT")


class DataPreview(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = _FUNDUS_PREVIEW
    preview_id: str
    node_id: str
    sampled_rows: int
    samples: list[DataSample]
    schema_: list[DatasetField] = Field(alias="schema")
    stats: list[DataColumnStats]
    node_stats: dict[str, DataNodeStats]
    diagnostics: list[PipelineDiagnostic]


class DataPreviewRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"node_id": "aug", "sample_rows": 200}
    node_id: str = Field(description="step to inspect")
    sample_rows: int = Field(DEFAULT_SAMPLE_ROWS, ge=1, le=MAX_SAMPLE_ROWS, description="source rows to sample")


class DataColumn(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "age", "dtype": "float64", "missing": 3, "values": ["22", "38"]}
    name: str
    dtype: str
    missing: int = Field(description="rows of the sample with no value")
    values: list[str] = Field(description="the most common values of the sample")


class DataColumnsRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"document": DataPipelineDocument.EXAMPLE, "node_id": "fill"}
    document: DataPipelineDocument = Field(description="the document as edited, saved or not")
    node_id: str = Field(description="the step whose input columns are wanted")


class DataCodeRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "fundus-prep", "document": DataPipelineDocument.EXAMPLE}
    name: str = Field(description="the pipeline's name, for the script's heading")
    document: DataPipelineDocument = Field(description="the document as edited, saved or not")


class DataInputColumns(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"columns": [DataColumn.EXAMPLE], "message": None}
    columns: list[DataColumn]
    message: str | None = Field(None, description="why there are no columns (no input yet, or an earlier step failed)")


class DataSample(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "s2",
        "label": "original",
        "before_file": "s2_before.png",
        "after_file": "s2_after.png",
        "fields": {"label": "Mild"},
    }
    id: str
    label: Literal["original", "augmented", "synthetic"] | None = Field(None)
    before_file: str | None = Field(None, description="file name for the files endpoint")
    after_file: str | None = Field(None)
    audio_file: str | None = Field(None, description="the row's clip (WAV) for the files endpoint")
    thumbnail_url: str | None = Field(
        None, description="inline picture of the sample after the step (data: URL); without it the UI loads after_file"
    )
    fields_: dict[str, Any] = Field(description="non-media values", alias="fields")


class DataFramework(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"value": "pandas", "label": "pandas"}
    value: str
    label: str
    disabled: bool = False
    note: str | None = Field(None, description="why a disabled framework is disabled")
    fuses: bool = Field(False, description="a build can run consecutive steps as one plan (DataPipelineDocument.fuse)")


class DataStepSpec(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "augment",
        "name": "Augment",
        "category": "transform",
        "icon": "automations",
        "description": "Random flips, rotations and colour jitter; adds copies.",
        "fields": [
            {
                "key": "apply_to",
                "label": "Apply to",
                "type": "select",
                "options": [{"value": "train", "label": "Train only"}, {"value": "all", "label": "All splits"}],
                "default": "train",
            },
            {"key": "hflip_p", "label": "Horizontal flip", "type": "probability", "default": 0.5},
            {
                "key": "rotation_degrees",
                "label": "Rotation, degrees",
                "type": "slider",
                "min": 0,
                "max": 45,
                "default": 15,
            },
            {
                "key": "colour_jitter",
                "label": "Colour jitter",
                "type": "text",
                "default": "brightness 0.2 · contrast 0.2",
            },
            {"key": "copies", "label": "Copies per image", "type": "number", "min": 1, "max": 10, "default": 2},
        ],
        "disabled": False,
        "modalities": ["image"],
    }
    id: str
    name: str
    category: Literal["source", "transform", "split", "output"]
    icon: str = Field("datapipe", description="name of the icon the UI draws for the step")
    description: str
    fields_: list[dict[str, Any]] = Field(
        description="stage-catalog field schema; besides its types, 'probability' is a 0..1 chance drawn as a switch"
        " (off = 0) with its value",
        alias="fields",
    )
    disabled: bool
    modalities: list[str] = Field(
        [],
        description="the kinds of rows the step is for (image, tabular, text): a source gives them, another step takes"
        " only them; empty = any kind",
    )
    frameworks: list[str] = Field(
        ["python"], description="the document frameworks this step runs on; 'python' is the built-in row engine"
    )
    ordered_inputs: bool = Field(
        False,
        description="the step tells its inputs apart (a Join), in the order their edges were drawn; the editor numbers"
        " them on the canvas",
    )


class DatasetField(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "label", "role": "label", "dtype": "int64", "shape": []}
    name: str
    role: Literal["input", "label", "other"]
    dtype: str
    shape: list[int | str]


for _model in (
    DataColumn,
    DataColumnsRequest,
    DataColumnStats,
    DataInputColumns,
    DataFramework,
    DataNodeStats,
    DataPipeline,
    DataPipelineDocument,
    DataPipelineNode,
    DataPipelineSummary,
    DataPipelineWrite,
    DataPreview,
    DataPreviewRequest,
    DataSample,
    DataStepSpec,
    DatasetField,
):
    _model.model_rebuild()
