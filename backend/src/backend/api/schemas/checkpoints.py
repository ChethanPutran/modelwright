"""Request and response models of run checkpoints and their retention."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


class Checkpoint(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ck_e20",
        "epoch": 20,
        "step": 4140,
        "metrics": {"val_accuracy": 0.906, "val_loss": 0.468},
        "size_bytes": 294649856,
        "state": "kept",
        "is_best": False,
        "is_last": True,
        "uri": "/app/var/models/run-11/checkpoints/epoch-20",
        "created_at": "2026-12-14T11:12:00Z",
    }
    id: str
    epoch: int | None = Field(None)
    step: int
    metrics: dict[str, float]
    size_bytes: int | None = Field(None, description="null once pruned")
    state: Literal["kept", "pruned"]
    is_best: bool
    is_last: bool
    uri: str | None = Field(None, description="artifact uri for download; null once pruned")
    promotable: bool = Field(
        True, description="false for pruned checkpoints and for a Model Studio graph's training state, which promote refuses"
    )
    created_at: datetime


# Validation accuracy after each of the run's twenty epochs (the checkpoint chart).
_VAL_ACC_BY_EPOCH = [
    0.62,
    0.71,
    0.76,
    0.79,
    0.81,
    0.833,
    0.85,
    0.858,
    0.866,
    0.874,
    0.88,
    0.886,
    0.893,
    0.897,
    0.902,
    0.906,
    0.912,
    0.908,
    0.905,
    0.906,
]


_BEST_EPOCH, _LAST_EPOCH = 17, 20


_KEPT_EPOCHS = {15, 16, 17, 20}


def _checkpoint(epoch: int) -> dict[str, Any]:
    """The checkpoint saved after one epoch of the example run: kept (with weights) or pruned."""
    acc = _VAL_ACC_BY_EPOCH[epoch - 1]
    kept = epoch in _KEPT_EPOCHS
    return {
        "id": f"ck_e{epoch}",
        "epoch": epoch,
        "step": epoch * 207,
        "metrics": {"val_accuracy": acc, "val_loss": round(1.6 - acc * 1.25, 3)},
        "size_bytes": 294649856 if kept else None,
        "state": "kept" if kept else "pruned",
        "is_best": epoch == _BEST_EPOCH,
        "is_last": epoch == _LAST_EPOCH,
        "uri": f"/app/var/models/run-11/checkpoints/epoch-{epoch}" if kept else None,
        "created_at": "2026-12-14T11:02:00Z",
    }


class CheckpointList(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "9a5e...",
        "run_number": 11,
        "node_id": "train",
        "summary": "retina-finetune · completed · 20 epochs · early stopping did not trigger",
        "metric": "val_accuracy",
        "metric_name": "Validation accuracy",
        "metric_labels": {"val_accuracy": "Val acc", "val_loss": "Val loss"},
        "metric_history": [[n + 1, v] for n, v in enumerate(_VAL_ACC_BY_EPOCH)],
        "best_checkpoint_id": "ck_e17",
        "items": [_checkpoint(e) for e in (20, 17, 16, 15, 14, 13, 12)],
        "retention": {
            "policy": {
                "keep_best": 3,
                "metric": "val_accuracy",
                "mode": "max",
                "keep_last": True,
                "quota_bytes": 5368709120,
            },
            "kept": 4,
            "kept_bytes": 1181116006,
            "pruned": 16,
            "freed_bytes": 4831838208,
            "typical_size_bytes": 293601280,
            "includes": ["weights", "optimizer", "rng"],
            "policy_label": "best 3 by val_acc + last",
        },
        "storage_used_bytes": 1181116006,
        "project_quota_bytes": 5368709120,
        "project_used_bytes": 1181116006,
        "promote_target": {"model_name": "retina-classifier", "next_version": 4},
    }
    execution_id: str = Field(description="the run's id, also when it was requested as 'latest'")
    run_number: int
    node_id: str
    summary: str = Field(description="e.g. 'completed · 20 epochs · early stopping did not trigger'")
    metric: str = Field(description="metric used for best, e.g. 'val_accuracy'")
    metric_name: str | None = Field(
        None, description="The metric in words, for the chart title ('Validation accuracy')"
    )
    metric_labels: dict[str, str] = Field(default_factory=dict, description="Column heading of each metric ('Val acc')")
    metric_history: list[list[float]] = Field(
        default_factory=list, description="[[epoch, value], ...] of the metric for every epoch, saved or not"
    )
    best_checkpoint_id: str | None = Field(None)
    items: list[Checkpoint] = Field(description="kept checkpoints and the most recently pruned ones, newest first")
    retention: CheckpointListRetention
    storage_used_bytes: int
    project_quota_bytes: int | None = Field(None)
    project_used_bytes: int | None = Field(None, description="null when project-wide checkpoint usage is not tracked")
    promote_target: CheckpointPromoteTarget | None = Field(
        None, description="Registry model the best checkpoint would be promoted to, and the version it would get"
    )


class CheckpointPromoteTarget(Contract):
    model_name: str
    next_version: int


class CheckpointListRetention(Contract):
    policy: CheckpointRetentionPolicy
    kept: int
    kept_bytes: int
    pruned: int | None = Field(None, description="null when pruned checkpoints are not recorded")
    freed_bytes: int | None = Field(None, description="null when pruned checkpoints are not recorded")
    typical_size_bytes: int | None = Field(None)
    includes: list[Literal["weights", "optimizer", "rng", "scheduler"]]
    policy_label: str | None = Field(None, description="The policy in words ('best 3 by val_acc + last')")


class CheckpointSweep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"steps": 4, "checkpoints": 11, "freed_bytes": 1181116006}
    steps: int = Field(description="training steps that lost checkpoints")
    checkpoints: int
    freed_bytes: int


class CheckpointRetentionPolicy(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "keep_best": 3,
        "metric": "val_accuracy",
        "mode": "max",
        "keep_last": True,
        "quota_bytes": 5368709120,
    }
    keep_best: int
    metric: str
    mode: Literal["max", "min"]
    keep_last: bool
    quota_bytes: int | None = Field(None, description="project checkpoint quota in bytes; null for none")
    swept: CheckpointSweep | None = Field(
        None, description="read only: what applying the policy to existing runs deleted (PUT with apply_to_existing)"
    )


class CheckpointPromoteRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"model_name": "retina-classifier", "note": "epoch 17, best val_acc"}
    model_name: str = Field(description="registry model to add a version to")
    note: str | None = Field(None)
