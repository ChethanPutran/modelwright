"""Response models of the run failure analysis."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.run_logs import LogEntry
from backend.api.schemas.base import Contract


def _log_line(line: int, level: str, message: str) -> dict[str, Any]:
    """One line of the failed run's log excerpt."""
    return {
        "line": line,
        "timestamp": "2026-12-13T21:07:12.004Z",
        "level": level,
        "node_id": "train",
        "message": message,
    }


class FailureAnalysis(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "node_id": "train",
        "error_type": "torch.OutOfMemoryError",
        "title": "CUDA out of memory: tried to allocate 2.1 GiB",
        "message": "CUDA out of memory. Tried to allocate 2.10 GiB; 1.12 GiB free",
        "explanation": "batch 64 with 12 attention heads needs about 25.6 GB at its peak, more than the 24 GB on this GPU."
        " Memory grew each epoch as activations were cached, and ran out at epoch 3, step 412.",
        "failed_at": {"epoch": 3, "step": 412, "elapsed_seconds": 192},
        "log_excerpt": [
            _log_line(3121, "info", "INFO  epoch 3 step 400  loss 0.612  lr 1.9e-3"),
            _log_line(3122, "info", "INFO  epoch 3 step 410  loss 0.598  lr 1.9e-3"),
            _log_line(3123, "warning", "WARN  allocator: 23.6 GiB reserved of 23.99 GiB"),
            _log_line(3124, "info", "Traceback (most recent call last):"),
            _log_line(3125, "info", '  File "core/engines/ml/modalities/text/trainer.py", line 214, in _step'),
            _log_line(3126, "info", "    loss = model(batch).loss"),
            _log_line(3127, "error", "torch.OutOfMemoryError: CUDA out of memory."),
            _log_line(3128, "error", "  Tried to allocate 2.10 GiB; 1.12 GiB free"),
        ],
        "machine": [
            {"label": "Machine", "value": "lab workstation"},
            {"label": "GPU", "value": "1× RTX 4090 · 24 GB"},
            {"label": "GPU memory", "value": "23.6 GB reserved (98%)"},
            {"label": "GPU utilisation", "value": "97%"},
            {"label": "CPU / RAM", "value": "38% · 21 of 64 GB"},
            {"label": "Driver", "value": "CUDA 12.4 · torch 2.5.1"},
        ],
        "settings_note": "Trial settings: lr 2e-3 · batch 64 · LoRA rank 8 · fp32",
        "run": {
            "number": 10,
            "pipeline_name": "retina-sweep-trial",
            "started_at": "2026-12-13T21:04:00+05:30",
            "ended_at": "2026-12-13T21:07:12+05:30",
            "machine": "lab workstation",
            "steps": [
                {"node_id": "data", "name": "Data", "status": "completed", "note": "fundus-2025-clean v3"},
                {"node_id": "preprocess", "name": "Preprocess", "status": "completed", "note": "cached"},
                {"node_id": "train", "name": "Training", "status": "failed", "note": None},
                {"node_id": "evaluate", "name": "Evaluate", "status": "skipped", "note": "skipped"},
                {"node_id": "optimize", "name": "Optimize", "status": "skipped", "note": "skipped"},
            ],
        },
        "suggested_fixes": [
            {
                "id": "smaller_batch",
                "title": "Retry with batch 32",
                "description": "Estimated peak 13.1 GB. Same effective batch with gradient accumulation 2.",
                "action": "rerun",
                "button_label": "Retry with Batch 32",
                "rerun": {
                    "overrides": {"train": {"batch_size": 32, "gradient_accumulation_steps": 2}},
                    "deterministic": False,
                    "resume_from": None,
                    "reuse_completed_steps": True,
                },
                "primary": True,
            },
            {
                "id": "bf16",
                "title": "Enable bf16 mixed precision",
                "description": "Halves activation memory; estimated peak 14.2 GB at batch 64.",
                "action": "edit_recipe",
                "rerun": None,
                "primary": False,
            },
            {
                "id": "resume",
                "title": "Resume from checkpoint at epoch 2",
                "description": "Keeps 2 finished epochs; applies the change above first.",
                "action": "open_checkpoints",
                "rerun": None,
                "primary": False,
            },
        ],
    }
    node_id: str
    error_type: str = Field(description="exception class, e.g. 'torch.OutOfMemoryError'")
    title: str
    message: str = Field(description="raw error")
    explanation: str | None = Field(None, description="likely cause")
    failed_at: FailureAnalysisFailedAt
    log_excerpt: list[LogEntry] = Field(description="lines around the error")
    machine: list[FailureAnalysisMachineItem] = Field(description="snapshot at failure")
    suggested_fixes: list[SuggestedFix]
    settings_note: str | None = Field(None, description="The failed step's settings in one line, under the machine")
    run: FailureRun | None = Field(None, description="The run's header and step strip")


class FailureRun(Contract):
    number: int = Field(description="per-project run number ('Run #10')")
    pipeline_name: str
    started_at: datetime | None = Field(None)
    ended_at: datetime | None = Field(None)
    machine: str | None = Field(None, description="where it ran")
    steps: list[FailureRunStep]


class FailureRunStep(Contract):
    node_id: str
    name: str
    status: Literal["pending", "running", "paused", "completed", "failed", "skipped", "cancelled"]
    note: str | None = Field(
        None,
        description="short line under the name ('cached', the dataset version); the failed step's comes from failed_at",
    )


class FailureAnalysisFailedAt(Contract):
    epoch: int | None = Field(None)
    step: int | None = Field(None)
    elapsed_seconds: int


class FailureAnalysisMachineItem(Contract):
    label: str
    value: str


class RerunRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "overrides": {"train": {"batch_size": 32, "gradient_accumulation_steps": 2}},
        "deterministic": False,
        "resume_from": {"node_id": "train", "checkpoint_id": "ck_e2"},
        "reuse_completed_steps": True,
    }
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict, description="node_id → settings patch")
    deterministic: bool = Field(False, description="pin the recorded seeds; default false")
    resume_from: RerunRequestResumeFrom | None = Field(None)
    reuse_completed_steps: bool = Field(True, description="keep the steps that finished; default true")


class RerunRequestResumeFrom(Contract):
    node_id: str
    checkpoint_id: str


class SuggestedFix(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "smaller_batch",
        "title": "Retry with batch 32",
        "description": "Estimated peak 13.1 GB.",
        "action": "rerun",
        "rerun": {
            "overrides": {"train": {"batch_size": 32}},
            "deterministic": False,
            "resume_from": None,
            "reuse_completed_steps": True,
        },
        "primary": True,
    }
    id: str
    title: str
    description: str
    action: Literal["rerun", "edit_recipe", "open_checkpoints"]
    rerun: RerunRequest | None = Field(None, description="body for POST .../rerun when action='rerun'")
    primary: bool = Field(description="shown as the header button")
    button_label: str | None = Field(None, description="the header button's text when primary ('Retry with Batch 32')")
