"""Request and response models of the runs routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


class ReproducibilityCheck(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "hardware_available",
        "title": "Same hardware class available",
        "detail": "gpu-box-1 · RTX 4090",
        "status": "good",
    }
    id: str
    title: str
    detail: str
    status: Literal["good", "warning", "failed"]


class RunComparison(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "9a5e...",
        "other_execution_id": "c41b...",
        "run_number": 11,
        "other_run_number": 14,
        "metrics": [
            {"name": "val_accuracy", "label": "Val accuracy", "value": 0.912, "other_value": 0.909, "diff": -0.003},
            {"name": "macro_f1", "label": "Macro F1", "value": 0.871, "other_value": 0.868, "diff": -0.003},
            {"name": "val_loss", "label": "Val loss", "value": 0.461, "other_value": 0.464, "diff": 0.003},
        ],
        "tolerance": 0.005,
        "matched": True,
    }
    execution_id: str
    other_execution_id: str
    run_number: int
    other_run_number: int
    metrics: list[RunComparisonMetricsItem]
    tolerance: float
    matched: bool


class RunComparisonMetricsItem(Contract):
    name: str
    label: str
    value: float | None = Field(None)
    other_value: float | None = Field(None)
    diff: float | None = Field(None)


class RunDetail(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "0e7c3d0a-4a43-4c39-9a1e-6e6c1b0f2b12",
        "number": 12,
        "pipeline_name": "retina-classifier",
        "project_id": "retina",
        "status": "running",
        "started_at": "2026-12-18T04:36:00Z",
        "ended_at": None,
        "started_by": {"user_id": "u_chethan04", "name": "Chethan"},
        "error": None,
        "control": None,
        "seed": 42,
        "code_commit": "5323ed9",
        "previous_execution_id": "9a5e...",
        "previous_number": 11,
        "origin": {
            "kind": "recipe",
            "recipe_id": "rc_resnet18_ft",
            "sweep_id": None,
            "trial_number": None,
            "params": None,
            "rerun_of": None,
        },
        "machine": "gpu-box-1",
        "steps": [
            {
                "node_id": "train",
                "name": "Train",
                "type": "training",
                "status": "running",
                "started_at": "2026-12-18T10:07:29Z",
                "ended_at": None,
                "progress": 63.0,
                "message": "epoch 19/30",
                "error": None,
                "settings": {"num_epochs": 30},
                "outputs": {},
                "depends_on": ["model_graph", "preprocess"],
                "epoch": 19,
                "epochs_total": 30,
                "eta_seconds": 240,
                "memory_used_gb": 9.4,
                "memory_reserved_gb": 12.0,
            }
        ],
    }
    execution_id: str
    number: int = Field(description="per-project run number ('Run #12')")
    pipeline_name: str
    project_id: str
    status: Literal["pending", "running", "paused", "completed", "failed", "cancelled", "interrupted"] = Field(
        description="'interrupted': the server stopped while the run was going"
    )
    started_at: datetime | None = Field(None)
    ended_at: datetime | None = Field(None)
    started_by: RunDetailStartedBy | None = Field(None)
    error: str | None = Field(None)
    control: str | None = Field(None, description="\"paused\" while the run is paused (or stopped), else null")
    seed: int | None = Field(None)
    code_commit: str | None = Field(None)
    previous_execution_id: str | None = Field(None, description="previous run of the same pipeline, for 'vs run #11'")
    previous_number: int | None = Field(None)
    origin: RunDetailOrigin | None = Field(None)
    machine: str | None = Field(None, description="The compute units or machines its steps ran on (D23 §11)")
    pipeline_revision: int | None = Field(
        None, description="revision of the saved pipeline the run started from; null for an ad hoc or older run"
    )
    recipe_binding: RunRecipeBinding | None = Field(
        None, description="the recipe revision that configured the run; null when no recipe did"
    )
    definition_hash: str | None = Field(None, description="sha256 of the pipeline document the run started with")
    steps: list[RunStep]


class RunRecipeBinding(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "rc_0123456789ab", "revision": 7, "requested": "latest"}
    id: str
    revision: int = Field(description="the revision the run used")
    requested: str = Field(description="what was asked for: 'latest' or a revision number")


class RunDetailOrigin(Contract):
    kind: Literal["recipe", "sweep_trial", "rerun", "pipeline"]
    recipe_id: str | None = Field(None)
    sweep_id: str | None = Field(None)
    trial_number: int | None = Field(None)
    params: dict[str, Any] | None = Field(None)
    rerun_of: str | None = Field(None)


class RunDetailStartedBy(Contract):
    user_id: str
    name: str


class RunPicture(Contract):
    node_id: str
    step_name: str = Field(description="the training step's name")
    step: int = Field(description="training step the model was at; the last one is the finished model")
    content_url: str = Field(
        description="grid of generated pictures (PNG), of clips (a looping WebP animation), or the spectrograms of sounds"
    )
    sound_url: str | None = Field(default=None, description="WAV file of the generated sounds, one after another")


class RunStepViews(Contract):
    node_id: str
    step_name: str
    views: list[dict[str, Any]] = Field(
        description="views of the core's viewers (D27 §6; `viewer`: image_grid, clips, sounds, chart, table, points, "
        "episode), as the step returned them; a view's files come with `file_urls`, an episode step's frame with "
        "`frame_url`"
    )


class RunViews(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "viewers": {"chart": "Chart", "episode": "Episode replay"},
        "steps": [
            {
                "node_id": "rollout",
                "step_name": "Roll out the policy",
                "views": [
                    {
                        "viewer": "chart",
                        "title": "Return per episode",
                        "x_label": "Episode",
                        "y_label": "Return",
                        "series": [{"name": "return", "points": [[1, -3.2], [2, -1.1], [3, 0.7]]}],
                    },
                    {
                        "viewer": "episode",
                        "title": "Last episode",
                        "steps": [
                            {
                                "frame": "frames/0.png",
                                "action": "right",
                                "reward": -0.1,
                                "frame_url": "/api/v1/pipelines/executions/0e7c3d0a/views/rollout/files/frames/0.png",
                            }
                        ],
                    },
                ],
            }
        ],
    }
    viewers: dict[str, str] = Field(description="every viewer the platform has, id to label")
    steps: list[RunStepViews] = Field(description="the run's steps that returned views, in run order")


class RunPictures(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "pictures": [
            {
                "node_id": "train",
                "step_name": "Train",
                "step": 600,
                "content_url": "/api/v1/pipelines/executions/0e7c3d0a/pictures/train/600",
            }
        ]
    }
    pictures: list[RunPicture] = Field(description="first step first; empty when the model makes no pictures")


class RunRecord(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "9a5e…",
        "run_number": 11,
        "inputs": [
            {
                "kind": "model_graph",
                "label": "retina-resnet18 rev 7",
                "ref": "mg_retina_resnet18@7",
                "sha256": "9f2c41e8a7d0…",
            },
            {"kind": "recipe", "label": "resnet18-finetune", "ref": "rc_resnet18_ft@9", "sha256": "41ab07c3e9f2…"},
            {"kind": "dataset", "label": "fundus-2025-clean@v3", "ref": "ds_8f21@v3", "sha256": "c07e5a12b4d9…"},
            {
                "kind": "container_image",
                "label": "modelwright/trainer",
                "ref": "modelwright/trainer@sha256:7d1e0b9fa3c2…",
                "sha256": "7d1e0b9fa3c2…",
            },
            {"kind": "package_lock", "label": "uv.lock", "ref": "uv.lock", "sha256": "e5a90c2d7718…"},
            {"kind": "code_commit", "label": "ddc8339 · main", "ref": "ddc8339", "sha256": None},
        ],
        "seeds": [
            {"name": "global", "label": "global", "value": "42"},
            {"name": "data_loader", "label": "data loader", "value": "42"},
            {"name": "cuda", "label": "CUDA", "value": "42"},
        ],
        "deterministic": False,
        "cudnn_benchmark": True,
        "hardware": "1× NVIDIA GeForce RTX 4090 · CUDA 12.4",
        "software": [
            {"name": "python", "label": "Python", "value": "3.12.7"},
            {"name": "torch", "label": "torch", "value": "2.5.1"},
            {"name": "transformers", "label": "transformers", "value": "4.47.0"},
            {"name": "peft", "label": "peft", "value": "0.14.0"},
            {"name": "numpy", "label": "numpy", "value": "2.2.0"},
            {"name": "cuda", "label": "CUDA", "value": "12.4"},
        ],
        "started_by": {"user_id": "u_chethan", "name": "Chethan"},
        "started_at": "2026-12-14T04:32:00Z",
        "checks": [
            {
                "id": "inputs_pinned",
                "title": "All inputs pinned by hash",
                "detail": "graph, recipe, dataset, image, lock file",
                "status": "good",
            },
            {
                "id": "artifacts_stored",
                "title": "Artifacts still stored",
                "detail": "dataset v3 and raw upload set present",
                "status": "good",
            },
            {
                "id": "deterministic",
                "title": "Deterministic mode was off",
                "detail": "a re-run may differ slightly",
                "status": "warning",
            },
            ReproducibilityCheck.EXAMPLE,
        ],
        "reruns": [{"execution_id": "c41b…", "run_number": 14, "started_at": "2026-12-16T09:00:00Z"}],
    }
    execution_id: str
    run_number: int
    inputs: list[RunRecordInputsItem]
    seeds: list[RunRecordValue] = Field(description="global, data_loader, cuda, in display order")
    deterministic: bool | None = Field(None, description="null when the run did not record it")
    cudnn_benchmark: bool | None = Field(None, description="null when the run did not record it")
    hardware: str | None = Field(
        None, description="'CPU' or '<n>× <GPU name> · CUDA <version>'; null when the run did not record it"
    )
    software: list[RunRecordValue] = Field(
        description="python, torch, transformers, peft, numpy (those installed), cuda, and 'platform' (package "
        "version) when no commit is known, in display order; empty for runs from before the environment was recorded"
    )
    started_by: RunRecordStartedBy | None = Field(None)
    started_at: datetime | None = Field(None)
    checks: list[ReproducibilityCheck]
    reruns: list[RunRecordRerunsItem]


class RunRecordInputsItem(Contract):
    kind: Literal["model_graph", "recipe", "dataset", "container_image", "package_lock", "code_commit", "path"] = Field(
        description="'path': a file or folder given by path that is not an uploaded dataset"
    )
    label: str
    ref: str
    sha256: str | None = Field(
        None,
        description="hex sha256 of the file (or of a folder's sorted relative paths and file hashes) when the step "
        "read it; null for a hub model name, a commit, or a run from before inputs were hashed",
    )


class RunRecordRerunsItem(Contract):
    execution_id: str
    run_number: int
    started_at: datetime


class RunRecordValue(Contract):
    """A named value of a run record (a seed, a package version), in the order the record lists them."""

    name: str = Field(description="e.g. 'data_loader'")
    label: str = Field(description="display name, e.g. 'data loader'")
    value: str


class RunRecordStartedBy(Contract):
    user_id: str
    name: str


class StepRound(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "loop", "name": "Repeat", "round": 2, "outcome": None, "chosen": None}
    id: str = Field(description="the repeat group of the pipeline")
    name: str
    round: int = Field(description="1 for the group's own steps")
    outcome: Literal["met", "unmet", "no_improvement"] | None = Field(None, description="set when the repeat has ended")
    chosen: bool | None = Field(None, description="whether the steps after the group read this round's outputs")


class RunStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "node_id": "evaluate",
        "name": "Evaluate",
        "type": "evaluation",
        "status": "pending",
        "started_at": None,
        "ended_at": None,
        "progress": None,
        "message": None,
        "error": None,
        "settings": {},
        "outputs": {},
        "depends_on": ["train"],
        "epoch": None,
        "epochs_total": None,
        "eta_seconds": None,
        "memory_used_gb": None,
        "memory_reserved_gb": None,
        "config_hash": None,
        "fingerprint": None,
        "signals": None,
        "ran_on": None,
        "repeat": None,
    }
    node_id: str
    name: str
    type_: str = Field(description="JobType value", alias="type")
    status: Literal["pending", "running", "paused", "completed", "failed", "cancelled", "skipped"]
    started_at: datetime | None = Field(None)
    ended_at: datetime | None = Field(None)
    progress: float | None = Field(None, description="0..100")
    message: str | None = Field(None)
    error: str | None = Field(None)
    settings: dict[str, Any]
    outputs: dict[str, str]
    depends_on: list[str]
    epoch: int | None = Field(None)
    epochs_total: int | None = Field(None)
    eta_seconds: int | None = Field(None)
    memory_used_gb: float | None = Field(None)
    memory_reserved_gb: float | None = Field(None)
    config_hash: str | None = Field(
        None, description="sha256 of the step's resolved settings (credential-like values left out)"
    )
    fingerprint: str | None = Field(
        None,
        description="sha256 of step type + config_hash + input content hashes + code version; null until the inputs"
        " are hashed",
    )
    signals: dict[str, Any] | None = Field(
        None, description="how the step ended, for gates and automations: target_met, stop_reason (D22 §4.6)"
    )
    ran_on: str | None = Field(None, description="The compute unit (D23) or machine the step ran on, when recorded")
    repeat: StepRound | None = Field(None, description="Which round of a repeat the step belongs to (D29 §11)")


class RunDiffHeader(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "execution_id": "9a5e...",
        "number": 11,
        "pipeline_revision": 3,
        "recipe_binding": {"id": "rc_0123456789ab", "revision": 7, "requested": "latest"},
        "definition_hash": None,
    }
    execution_id: str
    number: int | None = Field(None)
    pipeline_revision: int | None = Field(None)
    recipe_binding: RunRecipeBinding | None = Field(None)
    definition_hash: str | None = Field(None)


class RunDiffSetting(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"key": "learning_rate", "a": 0.001, "b": 0.0005}
    key: str
    a: Any = Field(None, description="the value in run A; null if A had no such setting")
    b: Any = Field(None, description="the value in run B; null if B had no such setting")


class RunDiffStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "node_id": "train",
        "name": "Train",
        "type": "model_training",
        "status": "changed",
        "changes": [{"key": "learning_rate", "a": 0.001, "b": 0.0005}],
        "fingerprint_a": None,
        "fingerprint_b": None,
    }
    node_id: str
    name: str
    type_: str = Field(alias="type")
    status: Literal["same", "changed", "added", "removed", "inherited"] = Field(
        description="changed: its own configuration differs; inherited: it is the same but an upstream step changed"
    )
    changes: list[RunDiffSetting] = Field(description="the settings that differ, for a changed step")
    fingerprint_a: str | None = Field(None)
    fingerprint_b: str | None = Field(None)


class RunDiff(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "a": RunDiffHeader.EXAMPLE,
        "b": RunDiffHeader.EXAMPLE,
        "first_changed": "train",
        "steps": [RunDiffStep.EXAMPLE],
    }
    a: RunDiffHeader
    b: RunDiffHeader
    first_changed: str | None = Field(None, description="the earliest changed, added or removed step in run order")
    steps: list[RunDiffStep]
