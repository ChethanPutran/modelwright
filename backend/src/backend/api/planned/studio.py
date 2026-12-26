"""Planned contracts: studio routes Doc Explainer builds on (docs/design/d21-screen-api-contracts.md, "Experiments").

``GET /model-studio/capabilities`` says what this server can train; ``/experiments`` trains several model graphs (arms)
with the same seeds, data and settings and compares them fairly. Doc Explainer calls these over HTTP: keep the paths and
fields stable, and only add to them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal, Self

from fastapi import APIRouter
from pydantic import Field, StringConstraints, model_validator

from backend.api.planned.base import planned
from backend.api.schemas.base import Contract, Page

SCREEN = "Experiments"
MAX_ARMS = 10
MAX_SEEDS = 20

ExperimentStatus = Literal["pending", "running", "paused", "completed", "stopped", "failed"]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Seed = Annotated[int, Field(ge=0, lt=2**32)]


# ---- GET /model-studio/capabilities ------------------------------------------------------------------------------


class TrainingProgramInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "supervised",
        "label": "Supervised (classification, regression)",
        "summary": "Cross-entropy or MSE on labelled data",
        "available": True,
    }
    id: str
    label: str
    summary: str
    available: bool = Field(description="false: listed as coming soon, a run that asks for it is refused")


class TaskInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "classification",
        "label": "Classification",
        "metrics": ["loss", "accuracy", "macro_f1"],
        "modalities": ["tabular", "image", "audio", "video"],
    }
    id: str
    label: str
    metrics: list[str]
    modalities: list[str]


class ComponentCatalogInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"hash": "sha256:5d0c...", "count": 89}
    hash: str = Field(description="changes when a component is added or changed: read /model-studio/components again")
    count: int


class CustomCodeInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"training": True, "isolation": "process", "reason": None}
    training: bool = Field(description="whether a graph with custom components can be trained on this server")
    isolation: Literal["process", "container"]
    reason: str | None = Field(None, description="why not, and what an operator can change, when training is false")


class DeviceInfo(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "cuda",
        "name": "NVIDIA GeForce RTX 4090",
        "memory_bytes": 25769803776,
    }
    kind: Literal["cpu", "cuda", "mps"]
    name: str
    memory_bytes: int | None = Field(None, description="total memory of the device; null when it is not known")


class StudioCapabilities(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "version": "0.1.0",
        "mgir_version": "0.1.0",
        "programs": [TrainingProgramInfo.EXAMPLE],
        "tasks": [TaskInfo.EXAMPLE],
        "components": ComponentCatalogInfo.EXAMPLE,
        "custom_code": CustomCodeInfo.EXAMPLE,
        "devices": [{"kind": "cpu", "name": "CPU", "memory_bytes": 68719476736}, DeviceInfo.EXAMPLE],
    }
    version: str = Field(description="Modelwright's version")
    mgir_version: str = Field(description="version of the model-graph document this server writes")
    programs: list[TrainingProgramInfo]
    tasks: list[TaskInfo]
    components: ComponentCatalogInfo
    custom_code: CustomCodeInfo
    devices: list[DeviceInfo] = Field(description="devices a run can use; the CPU is always listed")


# ---- /experiments ------------------------------------------------------------------------------------------------


class ExperimentArm(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "label": "Paper",
        "model_graph": "mg_0a1b2c3d4e5f",
        "graph_revision": None,
        "settings": {},
    }
    label: Label
    model_graph: str
    graph_revision: str | None = Field(None, description="revision hash; null pins the latest one at the start")
    settings: dict[str, Any] = Field(
        default_factory=dict, description="training settings of this arm only, over base_settings"
    )


class ExperimentCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "Wider second layer",
        "dataset": "ds_8f21",
        "data_seed": 0,
        "seeds": [1, 2, 3, 4, 5],
        "base_settings": {"num_epochs": 20, "batch_size": 64, "learning_rate": 0.001},
        "metric": "accuracy",
        "baseline": "Paper",
        "arms": [
            ExperimentArm.EXAMPLE,
            {"label": "Wider", "model_graph": "mg_5f4e3d2c1b0a", "graph_revision": None, "settings": {}},
        ],
    }
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    dataset: str = Field(description="dataset id, or a path the server may read; the same for every run")
    data_seed: Seed = Field(0, description="seed of the validation split: every run is evaluated on the same examples")
    seeds: list[Seed] = Field(
        min_length=1,
        max_length=MAX_SEEDS,
        description="initialisation, shuffling and dropout: one run per arm and seed",
    )
    base_settings: dict[str, Any] = Field(
        default_factory=dict, description="training settings shared by the arms (fields of the training stage)"
    )
    metric: str = Field(min_length=1, description="validation metric compared, e.g. accuracy or loss")
    baseline: Label | None = Field(None, description="label of the arm the others are compared with; null = the first")
    arms: list[ExperimentArm] = Field(min_length=1, max_length=MAX_ARMS)

    @model_validator(mode="after")
    def _arms_and_seeds_are_distinct(self) -> Self:
        labels = [arm.label for arm in self.arms]
        if len(set(labels)) != len(labels):
            raise ValueError("Two arms have the same label; give each arm its own")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("A seed is listed twice; it would repeat the same run")
        if self.baseline is not None and self.baseline not in labels:
            raise ValueError(f"baseline '{self.baseline}' is not the label of an arm ({', '.join(labels)})")
        return self


class ExperimentRun(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "arm": "Paper",
        "seed": 1,
        "execution_id": "5b1e0c9a-3f1e-4c55-9a51-0f6c2a1d7e11",
        "status": "completed",
        "metrics": {"accuracy": 0.871},
        "wall_seconds": 312.0,
        "error": None,
    }
    arm: str
    seed: int
    execution_id: str | None = Field(None, description="GET /pipelines/executions/{id}; null until the run starts")
    status: Literal["queued", "running", "paused", "completed", "stopped", "failed"]
    metrics: dict[str, float] = Field(default_factory=dict, description="final validation metrics")
    wall_seconds: float | None = Field(None, description="training time without pauses; null until the run ends")
    error: str | None = Field(None, description="what went wrong, when the run failed")


class ExperimentAccepted(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "exp_3c9d2e1f0a4b",
        "status": "running",
        "runs": [
            {
                "arm": arm,
                "seed": seed,
                "execution_id": None,
                "status": "queued",
                "metrics": {},
                "wall_seconds": None,
                "error": None,
            }
            for arm in ("Paper", "Wider")
            for seed in (1, 2, 3, 4, 5)
        ],
    }
    id: str
    status: ExperimentStatus
    runs: list[ExperimentRun]


class MetricSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"n": 5, "mean": 0.8706, "std": 0.0034, "ci_low": 0.8664, "ci_high": 0.8748}
    n: int = Field(description="completed runs that report the metric")
    mean: float
    std: float | None = Field(None, description="sample standard deviation; null with one run")
    ci_low: float | None = Field(None, description="95 % confidence interval of the mean; null with one run")
    ci_high: float | None = Field(None)


class ArmResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "label": "Paper",
        "model_graph": "mg_0a1b2c3d4e5f",
        "graph_revision": "sha256:0be2...",
        "settings": {},
        "metrics": {"accuracy": MetricSummary.EXAMPLE},
        "parameters": 13002,
        "training_flops": 124819200000,
        "wall_seconds": 311.0,
    }
    label: str
    model_graph: str
    graph_revision: str = Field(description="the revision every run of the arm trained")
    settings: dict[str, Any]
    metrics: dict[str, MetricSummary] = Field(description="over the completed seeds; empty until one completes")
    parameters: int
    training_flops: int | None = Field(None, description="estimated compute of one run; null when it is not known")
    wall_seconds: float | None = Field(None, description="mean time of a completed run")


class SeedDifference(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"seed": 1, "difference": 0.012}
    seed: int
    difference: float


class ArmComparison(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "arm": "Wider",
        "baseline": "Paper",
        "differences": [
            {"seed": seed, "difference": difference}
            for seed, difference in [(1, 0.012), (2, 0.008), (3, 0.010), (4, 0.015), (5, 0.008)]
        ],
        "mean_difference": 0.0106,
        "ci_low": 0.0069,
        "ci_high": 0.0143,
        "p_value": 0.0013,
        "method": "paired_t",
        "significant": True,
    }
    arm: str
    baseline: str
    differences: list[SeedDifference] = Field(description="arm minus baseline, for the seeds both completed")
    mean_difference: float
    ci_low: float | None = Field(None, description="95 % interval of the mean difference; null with one shared seed")
    ci_high: float | None = Field(None)
    p_value: float | None = Field(None)
    method: Literal["paired_t", "bootstrap"] | None = Field(
        None, description="paired t-test over the seeds; bootstrap with fewer than 5; null with one shared seed"
    )
    significant: bool | None = Field(None, description="the interval leaves out 0; null when there is no interval")


class Experiment(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "exp_3c9d2e1f0a4b",
        "name": "Wider second layer",
        "status": "completed",
        "dataset": "ds_8f21",
        "data_seed": 0,
        "seeds": [1, 2, 3, 4, 5],
        "base_settings": {"num_epochs": 20, "batch_size": 64, "learning_rate": 0.001},
        "metric": "accuracy",
        "direction": "maximize",
        "baseline": "Paper",
        "arms": [
            ArmResult.EXAMPLE,
            {
                "label": "Wider",
                "model_graph": "mg_5f4e3d2c1b0a",
                "graph_revision": "sha256:a41f...",
                "settings": {},
                "metrics": {"accuracy": {"n": 5, "mean": 0.8812, "std": 0.0044, "ci_low": 0.8757, "ci_high": 0.8867}},
                "parameters": 21450,
                "training_flops": 205920000000,
                "wall_seconds": 334.0,
            },
        ],
        "comparisons": [ArmComparison.EXAMPLE],
        "runs": [
            {
                "arm": arm,
                "seed": seed,
                "execution_id": f"run-{arm.lower()}-{seed}",
                "status": "completed",
                "metrics": {"accuracy": value},
                "wall_seconds": seconds,
                "error": None,
            }
            for arm, seconds, values in [
                ("Paper", 311.0, (0.871, 0.866, 0.875, 0.869, 0.872)),
                ("Wider", 334.0, (0.883, 0.874, 0.885, 0.884, 0.880)),
            ]
            for seed, value in enumerate(values, start=1)
        ],
        "eta_seconds": None,
        "created_at": "2026-12-26T10:00:00Z",
        "ended_at": "2026-12-26T10:54:00Z",
    }
    id: str
    name: str
    status: ExperimentStatus = Field(description="stopped and failed experiments keep their finished runs and results")
    dataset: str
    data_seed: int
    seeds: list[int]
    base_settings: dict[str, Any]
    metric: str
    direction: Literal["maximize", "minimize"] = Field(description="which way the metric is better")
    baseline: str
    arms: list[ArmResult]
    comparisons: list[ArmComparison] = Field(description="every other arm against the baseline, on the metric")
    runs: list[ExperimentRun]
    eta_seconds: int | None = Field(None, description="time left, estimated; null when unknown or ended")
    created_at: datetime
    ended_at: datetime | None = Field(None)


class ExperimentSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "exp_3c9d2e1f0a4b",
        "name": "Wider second layer",
        "status": "completed",
        "metric": "accuracy",
        "arms": ["Paper", "Wider"],
        "runs_completed": 10,
        "runs_total": 10,
        "created_at": "2026-12-26T10:00:00Z",
    }
    id: str
    name: str
    status: ExperimentStatus
    metric: str
    arms: list[str] = Field(description="arm labels, the baseline first")
    runs_completed: int
    runs_total: int
    created_at: datetime


router = APIRouter()

planned(
    router,
    "GET",
    "/model-studio/capabilities",
    screen=SCREEN,
    summary="What this server can train: programs, tasks, component catalog, custom code and devices",
    response=StudioCapabilities,
)
planned(
    router,
    "GET",
    "/experiments",
    screen=SCREEN,
    summary="Experiments of the project, newest first",
    response=Page[ExperimentSummary],
    query={"limit": "experiments per page", "cursor": "next_cursor of the page before"},
    example={"items": [ExperimentSummary.EXAMPLE], "next_cursor": None},
)
planned(
    router,
    "POST",
    "/experiments",
    screen=SCREEN,
    summary="Start one run for every arm and seed, on the same data and validation split",
    request=ExperimentCreate,
    response=ExperimentAccepted,
    status_code=201,
)
planned(
    router,
    "GET",
    "/experiments/{experiment_id}",
    screen=SCREEN,
    summary="An experiment with its runs, each arm's mean and interval, and the difference to the baseline",
    response=Experiment,
)
planned(
    router,
    "POST",
    "/experiments/{experiment_id}/{action}",
    screen=SCREEN,
    summary="Pause, resume or stop the whole experiment (action: pause | resume | stop); finished runs are kept",
    response=Experiment,
)
