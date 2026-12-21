"""Request and response models of the recipes routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, StringConstraints

from backend.api.schemas.base import Contract


class ExecutionAccepted(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"execution_id": "0e7c3d0a-4a43-4c39-9a1e-6e6c1b0f2b12"}
    execution_id: str


class RecipeRevisionInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"revision": 8, "saved_at": "2026-12-17T16:40:00Z", "viewable": True}
    revision: int
    saved_at: datetime | None = Field(None)
    viewable: bool = Field(description="kept in full, so it can be opened (revisions saved before that cannot)")


class Recipe(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "rc_resnet18_ft",
        "name": "ResNet-18 fine-tune",
        "revision": 9,
        "current_revision": 9,
        "revisions": [
            {"revision": 9, "saved_at": "2026-12-18T09:12:00Z", "viewable": True},
            {"revision": 8, "saved_at": "2026-12-17T16:40:00Z", "viewable": True},
        ],
        "sha256": "41ab07c3e9f2...",
        "model_graph_id": "mg_retina_resnet18",
        "model_graph_name": "retina-resnet18",
        "graph_revision": "7",
        "model_name": None,
        "dataset_id": "ds_8f21",
        "dataset_name": "fundus-2025-clean",
        "dataset_version": "v3",
        "settings": {
            "optimizer": "adamw",
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "scheduler": "cosine",
            "warmup_steps": 500,
            "batch_size": 32,
            "gradient_accumulation_steps": 2,
            "num_epochs": 20,
            "mixed_precision": "bf16",
            "grad_clip_enabled": True,
            "grad_clip": 1.0,
            "early_stopping": True,
            "early_stopping_patience": 5,
            "early_stopping_metric": "val_accuracy",
            "label_smoothing": 0.1,
            "checkpoint_every": "epoch",
            "keep_best": 3,
            "keep_best_metric": "val_accuracy",
            "resume_on_failure": True,
            "seed": 42,
            "deterministic": False,
            "training_loop": "standard",
            "loss": "cross_entropy",
            "class_weights": "from_data",
            "distributed_strategy": "single",
        },
        "yaml": "optimizer: adamw\nlearning_rate: 0.0003\n...",
        "edits_since_last_run": 3,
        "last_execution_id": "0e7c3d0a-4a43-4c39-9a1e-6e6c1b0f2b12",
        "updated_at": "2026-12-18T09:40:00Z",
    }
    id: str
    name: str
    revision: int = Field(description="the revision shown: the current one, or the one asked for with ?revision=")
    current_revision: int | None = Field(None, description="the recipe's newest revision")
    revisions: list[RecipeRevisionInfo] = Field(default_factory=list, description="revisions kept, newest first")
    sha256: str = Field(description="hash of the settings, used by the run record")
    model_graph_id: str | None = Field(None)
    model_graph_name: str | None = Field(None, description="Display name of the bound Model Studio graph")
    graph_revision: str | None = Field(None)
    model_name: str | None = Field(None, description="Hugging Face model for LM recipes")
    dataset_id: str | None = Field(None)
    dataset_name: str | None = Field(None, description="Display name of the bound dataset")
    dataset_version: str | None = Field(None)
    settings: dict[str, Any] = Field(description="keys are training stage catalog field keys")
    stages: dict[str, dict[str, Any]] = Field(default_factory=dict, description="settings of the other stages by stage id")
    yaml: str
    edits_since_last_run: int
    last_execution_id: str | None = Field(None)
    updated_at: datetime


class RecipeFormOption(Contract):
    value: Any
    label: str
    description: str | None = Field(None, description="Second line of a card option ('data parallel, 1–8 GPUs')")
    available: bool = Field(True, description="False = shown as 'coming soon' and not selectable")


class RecipeFormField(Contract):
    key: str = Field(description="Settings key the control edits")
    default: Any = Field(None, description="The stage default shown while the recipe leaves the setting unset")
    label: str
    control: Literal["select", "picker", "number", "text", "segmented", "switch", "cards", "multiselect"] = Field(
        description="picker: a choice drawn as a plain field (no arrow) that opens its options; multiselect: several "
        "of the options, stored as a list"
    )
    options: list[RecipeFormOption] | None = Field(None, description="Choices of select, segmented and cards controls")
    options_url: str | None = Field(
        None,
        description="A select whose choices come from an API list (a model graph, a data pipeline): the editor GETs this "
        "path and reads each item's `options_value` as the value and `options_label` as the text",
    )
    columns: Literal["one"] | None = Field(
        None, description="The setting names a column of the recipe's dataset: the editor suggests its columns"
    )
    options_value: str | None = Field(None, description="Item key holding the value (default 'id')")
    options_label: str | None = Field(None, description="Item key holding the text (default 'name')")
    switch_key: str | None = Field(None, description="Boolean setting shown as a switch before the input (on = used)")
    prefix: str | None = Field(None, description="Text between the switch and the input ('patience')")
    suffix: str | None = Field(
        None, description="Hint after the input, worked out for this recipe ('→ effective batch 64')"
    )
    width: int | None = Field(
        None, description="Input text width in px, without its padding and border; null = fill the row"
    )
    decimals: int | None = Field(
        None, description="Decimals a number shows ('1.0'); null = as stored, small values as 3e-4"
    )


class RecipeFormSection(Contract):
    title: str
    fields: list[RecipeFormField]
    full_width: bool = Field(False, description="Spans both columns of the form")
    chart: Literal["lr_schedule"] | None = Field(None, description="A chart drawn under the fields from the estimate")


class RecipeRunRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"compute_target_id": "gpu-box-1", "evaluate": True}
    compute_target_id: str | None = Field(None, description="null = scheduler decides")
    evaluate: bool = Field(description="add an evaluation step, default true")


class RecipeSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "rc_resnet18_ft",
        "name": "ResNet-18 fine-tune",
        "revision": 9,
        "model_graph_id": "mg_retina_resnet18",
        "model_graph_name": "Retina ResNet-18",
        "dataset_id": "ds_8f21",
        "dataset_name": "fundus-2025",
        "updated_at": "2026-12-18T09:40:00Z",
    }
    id: str
    name: str
    revision: int
    model_graph_id: str | None = Field(None)
    model_graph_name: str | None = Field(None, description="Display name of the bound graph (null once deleted)")
    dataset_id: str | None = Field(None)
    dataset_name: str | None = Field(None, description="Display name of the bound dataset (null once deleted)")
    updated_at: datetime


class RecipeWrite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "ResNet-18 fine-tune",
        "model_graph_id": "mg_retina_resnet18",
        "graph_revision": "7",
        "model_name": None,
        "dataset_id": "ds_8f21",
        "dataset_version": "v3",
        "settings": {"learning_rate": 0.0003},
        "yaml": None,
    }
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    model_graph_id: str | None = Field(None)
    graph_revision: str | None = Field(None)
    model_name: str | None = Field(None)
    dataset_id: str | None = Field(None)
    dataset_version: str | None = Field(None)
    settings: dict[str, Any] | None = Field(None)
    stages: dict[str, dict[str, Any]] | None = Field(
        None,
        description="settings of the other stages by stage id (preprocessing, evaluation, ...); omit to keep the stored ones",
    )
    yaml: str | None = Field(None, description="exactly one of settings / yaml")


class RecipeFromPipeline(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "Forecast TS recipe", "pipeline_id": "pl_a3af2bd8f62e"}
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    pipeline_id: str = Field(description="a saved pipeline of the project; it needs a Training step")


class RecipeEstimate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "basis": "dry_run",
        "device_label": "RTX 4090 24 GB",
        "memory_label": "VRAM",
        "peak_memory_gb": 6.8,
        "device_memory_gb": 24.0,
        "memory_breakdown_gb": {"weights": 0.1, "optimizer": 0.1, "activations": 5.9, "workspace": 0.7},
        "effective_batch": 64,
        "total_steps": 4140,
        "minutes_per_run": 25.0,
        "throughput": {"value": 330, "unit": "images/s"},
        "cost": {"amount": 0.42, "currency": "USD", "basis": "on-prem rate"},
        "parameters": {"total": 11200000, "trainable": 11200000},
        "lr_schedule": [
            [0, 0.0],
            [207, 0.000129],
            [414, 0.000257],
            [621, 0.000299],
            [828, 0.000293],
            [1035, 0.000283],
            [1242, 0.000269],
            [1449, 0.000251],
            [1656, 0.00023],
            [1863, 0.000206],
            [2070, 0.000181],
            [2277, 0.000154],
            [2484, 0.000128],
            [2691, 0.000102],
            [2898, 7.76e-05],
            [3105, 5.55e-05],
            [3312, 3.64e-05],
            [3519, 2.08e-05],
            [3726, 9.39e-06],
            [3933, 2.37e-06],
            [4140, 0.0],
        ],
        "fits": [
            {
                "compute_target_id": "gpu-box-1",
                "label": "gpu-box-1 · RTX 4090 24 GB",
                "verdict": "fits",
                "estimated_minutes": 25.0,
                "note": None,
            },
            {
                "compute_target_id": "lab-a100",
                "label": "lab-a100 · A100 40 GB",
                "verdict": "fits",
                "estimated_minutes": 14.0,
                "note": None,
            },
            {
                "compute_target_id": "laptop",
                "label": "laptop · RTX 3060 6 GB",
                "verdict": "fits_with_changes",
                "estimated_minutes": None,
                "note": "batch 16",
            },
            {
                "compute_target_id": "mac-mini",
                "label": "mac-mini · CPU only",
                "verdict": "too_slow",
                "estimated_minutes": None,
                "note": "too slow",
            },
        ],
        "suggestions": [
            {
                "text": "Batch 64 per device also fits on the RTX 4090 and would drop gradient accumulation.",
                "settings_patch": {"batch_size": 64, "gradient_accumulation_steps": 1},
            }
        ],
    }
    basis: Literal["dry_run", "formula"] = Field(description="how it was worked out")
    device_label: str = Field(description="device the dry run used")
    memory_label: str = Field("memory", description="What peak memory is of: 'VRAM' on a GPU, 'RAM' on CPU")
    peak_memory_gb: float | None = Field(None, description="null when the model size is not known before training")
    device_memory_gb: float | None = Field(None)
    memory_breakdown_gb: RecipeEstimateMemoryBreakdownGb | None = Field(None)
    effective_batch: int
    total_steps: int | None = Field(None, description="null when it depends on tokenizing the data (language models)")
    minutes_per_run: float | None = Field(None)
    throughput: RecipeEstimateThroughput | None = Field(None)
    cost: RecipeEstimateCost | None = Field(None)
    parameters: RecipeEstimateParameters | None = Field(None)
    lr_schedule: list[list[float]] = Field(description="[[step, learning_rate], ...] ≤ 100 points for the curve")
    fits: list[RecipeFit]
    suggestions: list[RecipeEstimateSuggestionsItem]


class RecipeEstimateCost(Contract):
    amount: float
    currency: str
    basis: str


class RecipeEstimateMemoryBreakdownGb(Contract):
    weights: float
    optimizer: float
    activations: float
    workspace: float


class RecipeEstimateParameters(Contract):
    total: int
    trainable: int


class RecipeEstimateRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"settings": {"batch_size": 64, "gradient_accumulation_steps": 1}}
    settings: dict[str, Any] | None = Field(
        None, description="unsaved form values to estimate; null = the saved revision"
    )


class RecipeEstimateSuggestionsItem(Contract):
    text: str
    settings_patch: dict[str, Any]


class RecipeEstimateThroughput(Contract):
    value: float
    unit: str


class RecipeFit(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "compute_target_id": "lab-a100",
        "label": "lab-a100 · A100 40 GB",
        "verdict": "fits",
        "estimated_minutes": 14.0,
        "note": None,
    }
    compute_target_id: str = Field(description="id from the compute registry")
    label: str
    verdict: Literal["fits", "fits_with_changes", "does_not_fit", "too_slow"]
    estimated_minutes: float | None = Field(None)
    note: str | None = Field(None)


RecipeEstimate.model_rebuild()
