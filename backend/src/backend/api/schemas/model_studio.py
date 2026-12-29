"""Request and response models of the model studio routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import UserRef


class ModalityTasks(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "modality": "vision",
        "label": "Vision",
        "item_label": "images",
        "dataset_kinds": ["image_folder"],
        "tasks": [{"id": "classification", "label": "Classification", "disabled": False, "disabled_reason": None}],
    }
    modality: str
    label: str
    item_label: str = Field(description="what one example of this modality is called, plural ('images', 'rows')")
    tasks: list[WizardTask]
    dataset_kinds: list[Literal["table", "text", "image_folder", "time_series", "folder", "file"]] = Field(
        description="dataset kinds that fit"
    )


class WizardTask(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "detection",
        "label": "Object detection",
        "disabled": True,
        "disabled_reason": "Coming soon",
    }
    id: str
    label: str
    disabled: bool
    disabled_reason: str | None = Field(None)


class DiffEdge(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"src": "block:out", "dst": "mean:x", "status": "removed"}
    src: str = Field(description="node:port")
    dst: str = Field(description="node:port")
    status: Literal["added", "removed", "unchanged"]


class DiffNode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "uid": "mean",
        "id": "mean",
        "label": "Mean pool",
        "definition": "Model",
        "status": "removed",
    }
    uid: str
    id: str
    label: str
    detail: str | None = Field(None, description="NEW, one-line summary under the label, e.g. 'heads 12 · RMSNorm'")
    definition: str
    status: Literal["added", "removed", "changed", "unchanged"]
    position: list[float] | None = Field(None, description="NEW, [x, y] of the node in the Merged view")


class DiffSize(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "parameters_before": 85800000,
        "parameters_after": 86390000,
        "training_bytes_before": 10093173145,
        "training_bytes_after": 10844792422,
        "batch_example": 32,
        "nodes_before": 8,
        "nodes_after": 9,
    }
    parameters_before: int
    parameters_after: int
    training_bytes_before: int | None = Field(None)
    training_bytes_after: int | None = Field(None)
    batch_example: int | None = Field(None, description="batch both estimates use")
    nodes_before: int
    nodes_after: int


class GraphChange(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "changed",
        "node_uid": "head",
        "node_id": "head",
        "label": "Classifier head",
        "setting": "input",
        "before": "Mean pool",
        "after": "Dropout",
    }
    kind: Literal["added", "removed", "changed"]
    node_uid: str
    node_id: str
    label: str
    setting: str | None = Field(None, description="param name, 'input' for rewiring, null for whole-node add/remove")
    before: str | None = Field(None, description="display text")
    after: str | None = Field(None, description="display text")


class GraphDiff(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "base": {
            "hash": "sha256:0be2...",
            "number": 38,
            "created_at": "2026-12-09T11:00:00Z",
            "parent": None,
            "author": {"id": "u_asha", "name": "Asha"},
        },
        "head": {
            "hash": "sha256:a41f...",
            "number": 42,
            "created_at": "2026-12-14T16:20:00Z",
            "parent": "sha256:9d0c...",
            "author": {"id": "u_chethan", "name": "Chethan"},
        },
        "nodes": [
            {
                "uid": uid,
                "id": uid,
                "label": label,
                "detail": detail,
                "definition": "Model",
                "status": status,
                "position": [x, y],
            }
            for uid, label, detail, status, x, y in [
                ("in", "Image input", "uint8 [B,3,224,224]", "unchanged", 20, 50),
                ("patch", "Patch embed", "conv 16×16 → 768", "unchanged", 200, 50),
                ("rope", "Rotary embeddings", "dim 64 · base 10000", "added", 380, 50),
                ("block", "Encoder × 12", "heads 12 · RMSNorm", "changed", 560, 50),
                ("pool", "CLS pool", "token 0", "unchanged", 740, 50),
                ("drop", "Dropout", "p 0.1", "added", 920, 50),
                ("mean", "Mean pool", "over tokens", "removed", 740, 200),
                ("head", "Classifier head", "768 → 5", "changed", 920, 200),
                ("loss", "Cross-entropy", "label smoothing 0.1", "unchanged", 560, 200),
            ]
        ],
        "edges": [
            {"src": "in:out", "dst": "patch:x", "status": "unchanged"},
            {"src": "patch:out", "dst": "rope:x", "status": "added"},
            {"src": "rope:out", "dst": "block:x", "status": "added"},
            {"src": "block:out", "dst": "pool:x", "status": "unchanged"},
            {"src": "pool:out", "dst": "drop:x", "status": "added"},
            {"src": "drop:out", "dst": "head:x", "status": "added"},
            {"src": "block:out", "dst": "mean:x", "status": "removed"},
            {"src": "mean:out", "dst": "head:x", "status": "removed"},
            {"src": "head:out", "dst": "loss:logits", "status": "unchanged"},
        ],
        "changes": [
            {
                "kind": kind,
                "node_uid": uid,
                "node_id": uid,
                "label": label,
                "setting": setting,
                "before": before,
                "after": after,
            }
            for kind, uid, label, setting, before, after in [
                ("added", "rope", "Rotary embeddings", None, None, "dim 64, base 10000"),
                ("added", "drop", "Dropout", None, None, "p 0.1 before head"),
                ("removed", "mean", "Mean pool", None, "mean over tokens", "— (CLS pool used)"),
                ("changed", "block", "Encoder × 12", "heads", "8", "12"),
                ("changed", "block", "Encoder × 12", "norm", "LayerNorm", "RMSNorm"),
                ("changed", "block", "Encoder × 12", "position", "learned absolute", "rotary"),
                ("changed", "head", "Classifier head", "input", "Mean pool", "Dropout"),
            ]
        ],
        "counts": {"added": 2, "removed": 1, "changed": 2, "unchanged": 4},
        "size": {
            "parameters_before": 85800000,
            "parameters_after": 86390000,
            "training_bytes_before": 10093173145,
            "training_bytes_after": 10844792422,
            "batch_example": 32,
            "nodes_before": 8,
            "nodes_after": 9,
        },
    }
    base: GraphRevision
    head: GraphRevision
    nodes: list[DiffNode] = Field(description="union of both revisions for the Merged view")
    edges: list[DiffEdge]
    changes: list[GraphChange] = Field(description="'Changed settings' table")
    counts: dict[str, int] = Field(description="added, removed, changed, unchanged")
    size: DiffSize


class GraphRef(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "mg_0a1b2c3d4e5f", "name": "tiny-mlp"}
    id: str
    name: str


class GraphRevision(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "hash": "sha256:a41f...",
        "number": 42,
        "created_at": "2026-12-14T16:20:00Z",
        "parent": "sha256:0be2...",
        "author": {"id": "u_chethan", "name": "Chethan"},
    }
    hash: str
    number: int = Field(description="NEW, 1-based ('rev 38')")
    created_at: datetime
    parent: str | None = Field(None)
    author: UserRef | None = Field(None, description="NEW")
    graph: GraphRef | None = Field(None, description="the graph this revision belongs to (set in a diff)")


class GraphRun(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "6f1d2c3a-0e1b-4c9d-9a51-2b8e7d4c1a90",
        "name": "Run #11",
        "revision": "sha256:a41f...",
        "status": "completed",
        "started_at": "2026-12-14T17:00:00Z",
        "dataset": "var/data/fundus-2025-clean",
        "recipe_hash": "sha256:3e9b...",
        "metrics": {"val_acc": 0.912},
    }
    execution_id: str
    name: str = Field(description="run display name, e.g. 'Run #11'")
    revision: str = Field(description="pinned revision hash")
    status: str = Field(description="execution status")
    started_at: datetime | None = Field(None)
    dataset: str | None = Field(None, description="training data input (path or dataset id)")
    recipe_hash: str | None = Field(None, description="sha256 of the training step settings")
    metrics: dict[str, float] = Field(description="e.g. {'accuracy': 0.912}")


class InstantiateModelTemplateRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "dataset_id": "ds_fundus_clean",
        "task_id": "classification",
        "num_classes": 5,
        "size": None,
        "name": "retina-resnet18",
    }
    dataset_id: str
    task_id: str
    num_classes: int | None = Field(None, description="default from the dataset")
    size: str | None = Field(None, description="size option id if the template has several")
    name: str | None = Field(None, description="graph name")


class InstantiatedModel(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "package": {"name": "retina-resnet18"},
        "summary": {
            "parameters": 11200000,
            "weights_bytes": 44800000,
            "training_bytes_estimate": 1503238553,
            "batch_example": 32,
        },
        "diagnostics": [],
    }
    package: dict[str, Any] = Field(description="MGIR package for POST /model-graphs")
    summary: dict[str, Any] = Field(
        description="validator summary (parameters, weights_bytes, training_bytes_estimate, batch_example)"
    )
    diagnostics: list[dict[str, Any]] = Field(description="validator diagnostics")


InstantiateModelTemplateRequest.model_rebuild()
InstantiatedModel.model_rebuild()
