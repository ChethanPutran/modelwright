"""Request and response models of the pipelines routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import ActorRef
from backend.core.engines.runs.models import Repeat


class PipelineCode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "format": "yaml",
        "text": "name: retina-classifier\nsteps:\n  - id: train\n    type: training\n",
    }
    format: Literal["yaml", "python"]
    text: str


class PipelineDefinition(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "pl_5d2e",
        "project_id": "p_3f9a1c2b7d10",
        "name": "retina-classifier",
        "revision": 14,
        "document": {
            "nodes": [
                {
                    "id": "data",
                    "type": "dataset",
                    "name": "Image folder",
                    "summary": "35,126 images",
                    "settings": {"dataset_id": "ds_fundus2025"},
                    "position": {"x": 16, "y": 40},
                },
                {
                    "id": "preprocess",
                    "type": "preprocessing",
                    "name": "Preprocess",
                    "summary": "224 px · 80/10/10",
                    "settings": {"image_size": 224, "validation_split": 0.1, "test_split": 0.1},
                    "position": {"x": 186, "y": 40},
                },
                {
                    "id": "graph",
                    "type": "model_graph",
                    "name": "Model graph",
                    "summary": "retina-cnn · rev 7",
                    "settings": {"model_graph": "mg_retina_cnn", "graph_revision": "7"},
                    "position": {"x": 16, "y": 190},
                },
                {
                    "id": "train",
                    "type": "training",
                    "name": "Train",
                    "summary": "30 epochs · AdamW",
                    "settings": {
                        "model_type": "graph",
                        "num_epochs": 30,
                        "batch_size": "64",
                        "learning_rate": 0.0003,
                        "optimizer": "adamw",
                        "scheduler": "cosine",
                        "early_stopping_patience": 5,
                    },
                    "position": {"x": 186, "y": 190},
                },
                {
                    "id": "evaluate",
                    "type": "evaluation",
                    "name": "Evaluate",
                    "summary": "accuracy · F1",
                    "settings": {},
                    "position": {"x": 356, "y": 190},
                },
                {
                    "id": "optimize",
                    "type": "optimization",
                    "name": "Optimize",
                    "summary": "int8 · ONNX",
                    "settings": {"optimization_type": "quantization"},
                    "position": {"x": 526, "y": 190},
                },
                {
                    "id": "batch",
                    "type": "batch_inference",
                    "name": "Batch inference",
                    "summary": "on holdout images",
                    "settings": {},
                    "position": {"x": 356, "y": 340},
                    "draft": True,
                },
                {
                    "id": "deploy",
                    "type": "deployment",
                    "name": "Deploy",
                    "summary": "Docker · /predict",
                    "settings": {"deployment_target": "local"},
                    "position": {"x": 526, "y": 340},
                },
            ],
            "edges": [
                {"source": "data", "target": "preprocess"},
                {"source": "graph", "target": "train", "input": "model"},
                {"source": "preprocess", "target": "train", "input": "dataset"},
                {"source": "train", "target": "evaluate"},
                {"source": "evaluate", "target": "optimize"},
                {"source": "optimize", "target": "deploy"},
                {"source": "train", "target": "batch"},
            ],
        },
        "updated_at": "2026-12-18T06:10:00Z",
        "updated_by": None,
        "latest_execution_id": "6c1e...",
        "latest_run": {
            "execution_id": "6c1e...",
            "status": "running",
            "started_at": "2026-12-18T06:05:48Z",
            "step": 4,
            "steps": 8,
            "nodes": {
                "data": {"status": "completed"},
                "preprocess": {"status": "completed"},
                "graph": {"status": "completed", "label": "Pinned"},
                "train": {
                    "status": "running",
                    "progress": 0.64,
                    "epoch": 19,
                    "epochs": 30,
                    "resources": {"cpus": 8, "ram_gb": 12, "gpus": 0},
                },
                "evaluate": {"status": "queued"},
                "optimize": {"status": "waiting"},
                "batch": {"status": "waiting"},
                "deploy": {"status": "waiting"},
            },
            "log_tail": [
                "10:12:04  epoch 18  train_loss 0.412  val_loss 0.468  val_acc 0.861",
                "10:12:41  epoch 19  train_loss 0.398  val_loss 0.462  val_acc 0.866",
                "10:12:41  checkpoint saved · checkpoints/epoch-19",
                "10:12:42  epoch 20  step 212 / 549  lr 2.1e-4",
            ],
        },
    }
    id: str
    project_id: str
    name: str
    revision: int
    document: PipelineDocument
    updated_at: datetime
    updated_by: ActorRef | None = Field(None)
    latest_execution_id: str | None = Field(None)
    latest_run: PipelineRunState | None = Field(
        None, description="the latest run of this pipeline, drawn over the canvas (null before the first run)"
    )


class PipelineDefinitionSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "pl_5d2e",
        "name": "retina-classifier",
        "revision": 14,
        "nodes": 8,
        "updated_at": "2026-12-18T10:10:00Z",
        "updated_by": {"user_id": "u_1", "name": "Chethan", "initials": "CH"},
        "last_run": {
            "execution_id": "6c1e...",
            "run_number": 12,
            "status": "running",
            "current_step": "Train",
            "progress": 0.64,
            "failed_step": None,
        },
    }
    id: str
    name: str
    revision: int
    nodes: int = Field(description="step count")
    updated_at: datetime
    updated_by: ActorRef | None = Field(None)
    last_run: ProjectLastRun | None = Field(None)


class PipelineDefinitionWrite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "retina-classifier",
        "document": {"nodes": [], "edges": []},
        "base_revision": 14,
    }
    name: str
    document: PipelineDocument
    base_revision: int | None = Field(None, description="required on PUT")


class PipelineDocEdge(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"source": "graph", "target": "train", "input": "model"}
    source: str
    target: str
    input: str | None = Field(None, description="target input field when explicit (@stage reference)")


class PipelineDiagnostic(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "node_id": "evaluate",
        "severity": "error",
        "message": "No upstream step produces a model for 'model_path'",
        "field": "model_path",
    }
    node_id: str | None = Field(None)
    severity: Literal["error", "warning"]
    message: str
    field: str | None = Field(None)


class PipelineDocNode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "graph",
        "type": "model_graph",
        "name": "Model graph",
        "settings": {"graph_id": "mg_retina_cnn", "revision": 7},
        "position": {"x": 420, "y": 40},
    }
    id: str
    type_: str = Field(
        description="stage id from GET /pipelines/stages ('dataset': an uploaded dataset as the source, planned)",
        alias="type",
    )
    name: str
    summary: str | None = Field(None, description="one line under the name on the canvas, from the settings")
    settings: dict[str, Any] = Field(description="stage config values")
    position: dict[str, float] = Field(description="{x, y}")
    draft: bool = Field(False, description="added from an assistant proposal and not applied yet (drawn dashed)")


class PipelineDocument(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"nodes": [], "edges": []}
    nodes: list[PipelineDocNode]
    edges: list[PipelineDocEdge]
    repeats: list[Repeat] = Field(default_factory=list, description="groups of steps that run in rounds (D29 §11)")


class PipelineNodeRunState(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "status": "running",
        "label": None,
        "progress": 0.64,
        "epoch": 19,
        "epochs": 30,
        "resources": {"cpus": 8, "ram_gb": 12, "gpus": 0},
    }
    status: Literal["waiting", "queued", "running", "paused", "completed", "failed", "stopped", "skipped"] = Field(
        description="'queued': the next step to start, its inputs are on their way (its incoming edge is drawn active)"
    )
    label: str | None = Field(None, description="status text when it differs from the status ('Pinned')")
    progress: float | None = Field(None, description="0..1 while running")
    epoch: int | None = Field(None)
    epochs: int | None = Field(None)
    resources: StepResources | None = Field(None, description="what the scheduler reserved for the step")


class PipelineRunState(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "6c1e...",
        "status": "running",
        "started_at": "2026-12-18T06:05:48Z",
        "step": 4,
        "steps": 8,
        "nodes": {"train": PipelineNodeRunState.EXAMPLE},
        "log_tail": ["10:12:41  epoch 19  train_loss 0.398  val_loss 0.462  val_acc 0.866"],
    }
    execution_id: str
    status: Literal["running", "paused", "completed", "failed", "stopped"]
    started_at: datetime
    step: int = Field(description="1-based number of the step running now (or the last one)")
    steps: int
    nodes: dict[str, PipelineNodeRunState] = Field(description="by document node id")
    log_tail: list[str] = Field(description="last lines of the running step's log, oldest first")


class StepResources(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"cpus": 8, "ram_gb": 12, "gpus": 0}
    cpus: int
    ram_gb: float
    gpus: int


class ProjectLastRun(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "a1b2...",
        "run_number": 4,
        "status": "failed",
        "current_step": None,
        "progress": None,
        "failed_step": "Train",
    }
    execution_id: str
    run_number: int = Field(description="per-project sequence number shown as #N")
    status: Literal["pending", "running", "paused", "completed", "failed", "cancelled", "interrupted"]
    current_step: str | None = Field(None, description="name of the running step")
    progress: float | None = Field(None, description="0..1 of the running step")
    failed_step: str | None = Field(None, description="name of the step that failed")


class ArtifactCategoryCount(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"category": "model_graph", "label": "Graph packages", "count": 3}
    category: Literal["dataset", "tokenizer", "model", "checkpoint", "predictions", "report", "model_graph", "endpoint"]
    label: str = Field(description="display label from the backend")
    count: int


class ArtifactCategoryCounts(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "total": 31,
        "project_name": "Vision experiments",
        "categories": [
            {"category": "dataset", "label": "Datasets", "count": 6},
            {"category": "model", "label": "Models", "count": 4},
            {"category": "checkpoint", "label": "Checkpoints", "count": 9},
            {"category": "predictions", "label": "Predictions", "count": 3},
            {"category": "report", "label": "Reports", "count": 5},
            {"category": "model_graph", "label": "Graph packages", "count": 3},
            {"category": "endpoint", "label": "Endpoints", "count": 1},
        ],
    }
    total: int
    project_name: str = Field("", description="name of the current project, for the 'N items in <project>' line")
    categories: list[ArtifactCategoryCount] = Field(description="in display order")


class ArtifactEntry(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "uri": "/app/var/models/optimization/11",
        "name": "optimization/11",
        "category": "model",
        "status": "succeeded",
        "tag": "int8",
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "run_number": 11,
        "created_at": "2026-12-14T16:05:00Z",
    }
    uri: str = Field(description="stored path or URL of the artifact")
    name: str = Field(description="short name: the output folder and its parent, e.g. 'training/12'")
    category: Literal["dataset", "tokenizer", "model", "checkpoint", "predictions", "report", "model_graph", "endpoint"]
    status: Literal["running", "succeeded", "failed", "stopped"] = Field(
        description="state of the step that writes it; 'running' while the step still writes"
    )
    tag: str | None = Field(None, description="short variant note from the backend, e.g. 'int8', 'LoRA'")
    execution_id: str
    run_number: int | None = Field(None)
    created_at: datetime


class ArtifactFile(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "evaluation.json", "size_bytes": 2458, "is_dir": False}
    name: str = Field(description="path relative to the artifact folder")
    size_bytes: int
    is_dir: bool = False


class ArtifactOverview(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "uri": "/app/var/models/optimization/11",
        "name": "optimization/11",
        "category": "model",
        "kind_label": "Model (optimized, int8)",
        "step_label": "Optimize",
        "run_number": 11,
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "location": "local",
        "object_store_copy": True,
        "used_by": ["Deployment dep-7f3a", "Batch inference run #11"],
        "made_from": ["training/11", "processed/11", "fundus@v3"],
        "files": [
            {"name": "config.json", "size_bytes": 812, "is_dir": False},
            {"name": "evaluation.json", "size_bytes": 2458, "is_dir": False},
            {"name": "model.int8.pt", "size_bytes": 1992294, "is_dir": False},
            {"name": "labels.txt", "size_bytes": 41, "is_dir": False},
            {"name": "model.onnx", "size_bytes": 3984588, "is_dir": False},
            {"name": "card.md", "size_bytes": 3310, "is_dir": False},
        ],
    }
    uri: str
    name: str
    category: Literal["dataset", "tokenizer", "model", "checkpoint", "predictions", "report", "model_graph", "endpoint"]
    kind_label: str = Field(description="display kind from the backend, e.g. 'Model (optimized, int8)'")
    step_label: str = Field(description="label of the stage that produced it, e.g. 'Optimize'")
    run_number: int | None = Field(None)
    execution_id: str
    location: Literal["local", "s3", "url"]
    object_store_copy: bool = Field(False, description="a copy is also in the object store (d16)")
    used_by: list[str] = Field(description="display labels of what consumes it (deployments, runs), from lineage")
    made_from: list[str] = Field(description="short names of its inputs, nearest first, from lineage")
    files: list[ArtifactFile] = Field(description="files of a folder artifact (top level); empty for a single file")


class ArtifactFilePreview(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "evaluation.json",
        "size_bytes": 2458,
        "format": "json",
        "content": (
            '{\n  "accuracy": 0.849,\n  "macro_f1": 0.770,\n  "per_class": {\n    "No DR": 0.965, "Mild": 0.402,\n'
            '    "Moderate": 0.644, …\n  },\n  "samples": 3513\n}'
        ),
        "truncated": True,
    }
    name: str
    size_bytes: int
    format: Literal["json", "text", "image", "binary"]
    content: str | None = Field(None, description="the start of a text file, abridged by the backend; None for binary")
    truncated: bool = Field(False, description="content is shortened")


ARTIFACT_ENTRIES_EXAMPLE: list[dict[str, Any]] = [
    {
        "uri": "/app/var/models/training/12",
        "name": "training/12",
        "category": "model",
        "status": "running",
        "tag": None,
        "execution_id": "9d2f4b6a-7c1e-4e3a-8b5d-1f0a2c3e4d5b",
        "run_number": 12,
        "created_at": "2026-12-18T08:40:00Z",
    },
    ArtifactEntry.EXAMPLE,
    {
        "uri": "/app/var/models/training/11",
        "name": "training/11",
        "category": "model",
        "status": "succeeded",
        "tag": None,
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "run_number": 11,
        "created_at": "2026-12-14T15:10:00Z",
    },
    {
        "uri": "/app/var/models/training/9",
        "name": "training/9",
        "category": "model",
        "status": "succeeded",
        "tag": None,
        "execution_id": "2c4d6e8f-1a3b-4c5d-8e9f-0a1b2c3d4e5f",
        "run_number": 9,
        "created_at": "2026-12-10T10:30:00Z",
    },
]


StripKind = Literal["data", "graph", "run", "model", "deployment"]


class LineageStripItem(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "label": "retina-classifier v3",
        "detail": "production",
        "id": "retina-classifier",
        "version": 3,
        "uri": "/app/var/models/optimization/11",
        "current": False,
    }
    label: str
    detail: str | None = Field(default=None, description="a version, stage or run that tells it apart from others of its name")
    id: str | None = Field(
        default=None, description="id its own page uses (a model's is its name); None when it has no page, only a lineage"
    )
    version: int | None = Field(default=None, description="version of a registered model")
    uri: str | None = Field(default=None, description="artifact uri of data or a model")
    current: bool = Field(default=False, description="true for the object the strip was asked about")


class LineageStripStage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "model",
        "label": "Model",
        "items": [LineageStripItem.EXAMPLE],
        "more": 0,
    }
    kind: StripKind
    label: str
    items: list[LineageStripItem] = Field(description="the object itself first, then named ones, then the newest")
    more: int = Field(default=0, description="how many further objects of this kind are connected but not listed")


class LineageStrip(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"stages": [LineageStripStage.EXAMPLE]}
    stages: list[LineageStripStage] = Field(description="in the order data, graph, run, model, deployment; empty ones left out")
