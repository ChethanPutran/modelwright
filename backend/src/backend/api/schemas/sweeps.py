"""Request and response models of the sweeps routes (d21 "Sweeps"): hyperparameter sweeps over a training recipe."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, StringConstraints

from backend.api.schemas.base import Contract


def _trial(number: int, status: str, lr: float, batch: int, rank: int, epochs: int, value: float) -> dict[str, Any]:
    """One trial of the sweep example (GET /sweeps/{sweep_id}/trials)."""
    return {
        "number": number,
        "status": status,
        "params": {"learning_rate": lr, "batch_size": batch, "lora_r": rank},
        "epochs_completed": epochs,
        "epochs_total": 12,
        "objective_value": value,
        "execution_id": f"tr{number:02d}-run",
        "started_at": None,
        "ended_at": None,
    }


# The sweep's eighteen trials so far: the scatter, the best-so-far curve and the trial table.
SWEEP_TRIALS_EXAMPLE = [
    _trial(1, "pruned", 0.001, 16, 8, 4, 0.78),
    _trial(2, "completed", 0.0001, 32, 16, 12, 0.81),
    _trial(3, "completed", 0.0005, 64, 32, 12, 0.84),
    _trial(4, "pruned", 3e-05, 16, 8, 4, 0.74),
    _trial(5, "completed", 0.0002, 32, 16, 12, 0.87),
    _trial(6, "pruned", 0.0008, 64, 32, 4, 0.8),
    _trial(7, "pruned", 0.0001, 64, 8, 4, 0.83),
    _trial(8, "completed", 0.0004, 16, 16, 12, 0.88),
    _trial(9, "completed", 6e-05, 32, 32, 12, 0.79),
    _trial(10, "pruned", 0.002, 32, 8, 4, 0.71),
    _trial(11, "completed", 0.0003, 64, 16, 12, 0.89),
    _trial(12, "completed", 0.00025, 16, 32, 12, 0.9),
    _trial(13, "completed", 0.00015, 32, 8, 12, 0.88),
    _trial(14, "completed", 0.0003, 32, 16, 12, 0.912),
    _trial(15, "completed", 0.0005, 32, 32, 12, 0.89),
    _trial(16, "running", 0.00035, 32, 8, 11, 0.905),
    _trial(17, "running", 0.0002, 64, 16, 8, 0.886),
    _trial(18, "running", 0.0004, 32, 32, 9, 0.9),
]


class SweepRename(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "lr x batch (second pass)"}
    name: str = Field(min_length=1, max_length=255)


class Sweep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "sw_07",
        "name": "lr × batch × LoRA rank",
        "recipe_id": "rc_resnet18_ft",
        "status": "running",
        "strategy": "bayesian",
        "objective": {
            "metric": "val_accuracy",
            "direction": "maximize",
            "label": "val accuracy",
            "short_label": "Val acc",
            "metric_label": "accuracy",
        },
        "max_trials": 24,
        "parallel_trials": 3,
        "search_space": [
            {
                "key": "learning_rate",
                "label": "Learning rate",
                "short_label": "lr",
                "kind": "log_uniform",
                "low": 1e-05,
                "high": 0.003,
                "values": None,
            },
            {
                "key": "batch_size",
                "label": "Batch",
                "short_label": "batch",
                "kind": "choice",
                "low": None,
                "high": None,
                "values": [16, 32, 64],
            },
            {
                "key": "lora_r",
                "label": "LoRA rank",
                "short_label": "r",
                "kind": "choice",
                "low": None,
                "high": None,
                "values": [8, 16, 32],
            },
        ],
        "pruner": {"kind": "median", "warmup_epochs": 4},
        "trials_completed": 10,
        "trials_running": 3,
        "trials_pruned": 5,
        "trials_failed": 0,
        "best": {
            "trial_number": 14,
            "value": 0.912,
            "params": {"learning_rate": 0.0003, "batch_size": 32, "lora_r": 16},
        },
        "compute_hours": 6.1,
        "eta_seconds": 7200,
        "created_at": "2026-12-18T04:00:00Z",
        "table_trials": [14, 16, 12, 18, 8, 10],
    }
    id: str
    name: str
    recipe_id: str
    pipeline_id: str | None = Field(None, description="the saved pipeline each trial runs, if any")
    pipeline_revision: int | None = Field(None)
    status: Literal["pending", "running", "paused", "completed", "stopped", "failed"]
    strategy: Literal["grid", "random", "bayesian"]
    objective: SweepObjective
    max_trials: int
    parallel_trials: int
    search_space: list[SweepParameter]
    pruner: SweepPruner
    trials_completed: int
    trials_running: int
    trials_pruned: int
    trials_failed: int
    best: SweepBest | None = Field(None)
    compute_hours: float
    eta_seconds: int | None = Field(None)
    created_at: datetime
    table_trials: list[int] | None = Field(
        None,
        description=(
            "trial numbers the overview's Trials table lists, in order: the best, the running ones and notable"
            " finished or pruned ones; null lists every trial by objective"
        ),
    )


class SweepBest(Contract):
    trial_number: int
    value: float
    params: dict[str, Any]


class SweepCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "lr × batch × LoRA rank",
        "recipe_id": "rc_resnet18_ft",
        "strategy": "bayesian",
        "objective": {"metric": "val_accuracy", "direction": "maximize"},
        "max_trials": 24,
        "parallel_trials": 3,
        "search_space": [
            {"key": "learning_rate", "label": "", "kind": "log_uniform", "low": 1e-05, "high": 0.003, "values": None}
        ],
        "pruner": {"kind": "median", "warmup_epochs": 4},
    }
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    recipe_id: str
    pipeline_id: str | None = Field(
        None, description="a saved pipeline whose training step runs each trial; omit to run the recipe alone"
    )
    strategy: Literal["grid", "random", "bayesian"]
    objective: SweepCreateObjective
    max_trials: int
    parallel_trials: int
    search_space: list[SweepParameter] = Field(description="label ignored")
    pruner: SweepCreatePruner


class SweepCreateObjective(Contract):
    metric: str
    direction: Literal["maximize", "minimize"]


class SweepCreatePruner(Contract):
    kind: Literal["none", "median"]
    warmup_epochs: int


class SweepObjective(Contract):
    metric: str
    direction: Literal["maximize", "minimize"]
    label: str
    short_label: str | None = Field(None, description="Column heading of the objective in the trial table ('Val acc')")
    metric_label: str | None = Field(None, description="The metric without its split, for 'Best accuracy so far'")


class SweepParameter(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "learning_rate",
        "label": "Learning rate",
        "kind": "log_uniform",
        "low": 1e-05,
        "high": 0.003,
        "values": None,
    }
    key: str = Field(description="training catalog field key")
    label: str
    short_label: str | None = Field(None, description="Short name in a parameter summary ('lr 3e-4 · batch 32 · r 16')")
    kind: Literal["choice", "uniform", "log_uniform", "int_uniform"]
    low: float | None = Field(None)
    high: float | None = Field(None)
    values: list[Any] | None = Field(None)


class SweepPruner(Contract):
    kind: Literal["none", "median"]
    warmup_epochs: int


class SweepTrial(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "number": 14,
        "status": "completed",
        "params": {"learning_rate": 0.0003, "batch_size": 32, "lora_r": 16},
        "epochs_completed": 12,
        "epochs_total": 12,
        "objective_value": 0.912,
        "execution_id": "3d1f...",
        "started_at": "2026-12-18T06:10:00Z",
        "ended_at": "2026-12-18T06:31:00Z",
    }
    number: int
    status: Literal["queued", "running", "completed", "pruned", "stopped", "failed"] = Field(
        description="stopped: the sweep was stopped while the trial ran"
    )
    params: dict[str, Any]
    epochs_completed: int
    epochs_total: int
    objective_value: float | None = Field(None)
    execution_id: str | None = Field(None)
    started_at: datetime | None = Field(None)
    ended_at: datetime | None = Field(None)


Sweep.model_rebuild()
SweepCreate.model_rebuild()
