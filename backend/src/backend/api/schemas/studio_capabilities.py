"""Response of ``GET /model-studio/capabilities`` (d21 "Experiments"): what this server can train. Doc Explainer reads it
over HTTP: keep the fields stable, and only add to them."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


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
