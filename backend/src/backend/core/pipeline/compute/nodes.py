"""Compute nodes and their units (D23 §4): the machines that run workers and the worker plan of each.

A **node** is a machine (local, registered, SSH, cloud or Kubernetes); its id is the machine id its workers report. A
**compute unit** is one worker on it: one OS process (or, later, container or pod) with the GPUs, pools and limits it
may use. The plan of a node is its list of units; ``validate_plan`` holds the rules of §4.3 and ``auto_layout`` the
default (one unit per GPU, or one CPU unit). Pure models: the store is ``node_store`` and the delivery ``plan``.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

NODE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$"
UNIT_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$"
_NODE_ID_RE = re.compile(NODE_ID_PATTERN)

# Job classes a unit accepts (§8.2): GPU steps, CPU steps, model deployments.
KNOWN_POOLS = ("gpu", "cpu", "deploy")
BASE_ENVIRONMENT = "base"  # the normal worker (D23 §10.3; compute/environments.py)


class NodeKind(StrEnum):
    LOCAL = "local"
    REGISTERED = "registered"
    SSH = "ssh"
    CLOUD = "cloud"
    KUBERNETES = "kubernetes"


class Runtime(StrEnum):
    """How a node starts its units (§7): ``process`` and ``docker`` are built (``auto`` picks one per node, §7.4);
    ``kubernetes`` is planned."""

    AUTO = "auto"
    PROCESS = "process"
    DOCKER = "docker"
    KUBERNETES = "kubernetes"


class NodeStatus(StrEnum):
    ONLINE = "online"
    LOST = "lost"
    DRAINING = "draining"


class PlanError(ValueError):
    """A plan breaks the rules of D23 §4.3; ``problems`` lists each broken rule in words."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def parse_pools(value: str | list[str] | None) -> list[str]:
    """``"gpu,cpu"`` or a list → the pools, in order and without repeats; an unknown pool raises ValueError."""
    items = value.split(",") if isinstance(value, str) else list(value or [])
    pools: list[str] = []
    for item in (part.strip().lower() for part in items):
        if not item:
            continue
        if item not in KNOWN_POOLS:
            raise ValueError(f"unknown pool {item!r} (known: {', '.join(KNOWN_POOLS)})")
        if item not in pools:
            pools.append(item)
    return pools


def parse_gpus(value: str) -> list[int]:
    """``"0,1"`` → [0, 1]; ``"none"`` or ``""`` → [] (a CPU-only worker). A negative or non-number index raises
    ValueError."""
    text = value.strip().lower()
    if text in {"", "none"}:
        return []
    gpus: list[int] = []
    for part in text.split(","):
        index = int(part.strip())
        if index < 0:
            raise ValueError(f"GPU index {index} is negative")
        if index not in gpus:
            gpus.append(index)
    return gpus


class GpuInfo(BaseModel):
    """A GPU the node has, as its agent detected it."""

    index: int = Field(ge=0)
    name: str = ""
    memory_gb: float | None = Field(default=None, ge=0)


class Node(BaseModel):
    id: str = Field(pattern=NODE_ID_PATTERN, description="The machine id its workers report")
    name: str = Field(default="", max_length=120)
    kind: NodeKind = NodeKind.REGISTERED
    host: str | None = Field(default=None, max_length=255)
    user: str | None = Field(default=None, max_length=64)
    provider: str | None = Field(default=None, max_length=64)
    runtime: Runtime = Runtime.AUTO
    allow_gpu_sharing: bool = False
    status: NodeStatus = NodeStatus.ONLINE
    gpus: list[GpuInfo] = Field(default_factory=list)


class ComputeUnit(BaseModel):
    id: str = Field(description="<node id>/<unit name>, also the worker id")
    name: str = Field(pattern=UNIT_NAME_PATTERN)
    node_id: str = Field(pattern=NODE_ID_PATTERN)
    gpus: list[int] = Field(default_factory=list, description="GPU indices on the node; empty = a CPU unit")
    gpu_memory_fraction: float | None = Field(default=None, gt=0, le=1)
    cpu_cores: float | None = Field(default=None, gt=0)
    memory_gb: float | None = Field(default=None, gt=0)
    pools: list[str] = Field(default_factory=list)
    runtime: Runtime | None = Field(default=None, description="None = the node's runtime")
    rate: float | None = Field(default=None, ge=0, description="Price per hour (§11)")
    project_ids: list[str] = Field(
        default_factory=list, description="Projects whose steps only it runs (§8.6); empty = any project"
    )
    environment: str = Field(
        default=BASE_ENVIRONMENT, pattern=UNIT_NAME_PATTERN, description="The engine environment it runs (§10.3)"
    )
    desired: Literal["running", "stopped"] = "running"

    @field_validator("pools", mode="before")
    @classmethod
    def _known_pools(cls, value: str | list[str] | None) -> list[str]:
        return parse_pools(value)

    @field_validator("project_ids")
    @classmethod
    def _project_ids(cls, value: list[str]) -> list[str]:
        found = [project.strip() for project in value if project.strip()]
        return list(dict.fromkeys(found))

    @field_validator("gpus")
    @classmethod
    def _gpu_indices(cls, value: list[int]) -> list[int]:
        if any(index < 0 for index in value):
            raise ValueError("GPU indices are 0 or more")
        if len(set(value)) != len(value):
            raise ValueError("a GPU is listed twice")
        return value

    @classmethod
    def make(cls, node_id: str, name: str, **fields: object) -> ComputeUnit:
        return cls(id=unit_id(node_id, name), name=name, node_id=node_id, **fields)  # type: ignore[arg-type]

    def default_pools(self) -> list[str]:
        """The pools it takes: its own, else ``gpu`` for a GPU unit and ``cpu`` for a CPU unit."""
        return self.pools or (["gpu"] if self.gpus else ["cpu"])


def unit_id(node_id: str, name: str) -> str:
    return f"{node_id}/{name}"


def is_node_id(value: str) -> bool:
    return bool(_NODE_ID_RE.match(value))


def validate_plan(node: Node, units: list[ComputeUnit]) -> None:
    """Raise PlanError listing every broken rule (§4.3): a unit of another node or with a wrong id, a repeated unit,
    a GPU index the node does not have, GPUs shared without ``allow_gpu_sharing``, or memory fractions over 1 on a
    GPU. A node whose GPUs are not known yet (no agent has reported) skips the index check."""
    problems: list[str] = []
    seen: set[str] = set()
    known = {gpu.index for gpu in node.gpus}
    users: dict[int, list[ComputeUnit]] = {}
    for unit in units:
        if unit.node_id != node.id:
            problems.append(f"unit {unit.name} belongs to node {unit.node_id}, not {node.id}")
        if unit.id != unit_id(unit.node_id, unit.name):
            problems.append(f"unit {unit.name} has id {unit.id}, expected {unit_id(unit.node_id, unit.name)}")
        if unit.name in seen:
            problems.append(f"unit {unit.name} is listed twice")
        seen.add(unit.name)
        missing = [index for index in unit.gpus if known and index not in known]
        if missing:
            problems.append(f"unit {unit.name} uses GPU {', '.join(map(str, missing))}, which {node.id} does not have")
        if unit.desired == "running":
            for index in unit.gpus:
                users.setdefault(index, []).append(unit)
    for index, sharing in sorted(users.items()):
        if len(sharing) < 2:  # noqa: PLR2004 - two units on one GPU is sharing
            continue
        names = ", ".join(unit.name for unit in sharing)
        if not node.allow_gpu_sharing:
            problems.append(f"GPU {index} is used by {names}; turn on GPU sharing for {node.id} to allow this")
            continue
        total = sum(unit.gpu_memory_fraction or 1.0 for unit in sharing)
        if total > 1.0 + 1e-9:
            problems.append(
                f"GPU {index} is shared by {names} with memory fractions summing to {total:g}; they must sum to 1 or "
                "less (a unit without a fraction counts as 1)"
            )
    if problems:
        raise PlanError(problems)


def auto_layout(node: Node, cpu_units: int = 1) -> list[ComputeUnit]:
    """The default plan (§7.4, W8): one dedicated unit per GPU (pool ``gpu``) plus ``cpu_units`` CPU units (pool
    ``cpu``; at least one on a node without GPUs). It never overlaps GPUs. Deploy-pool units are not added yet."""
    units = [
        ComputeUnit.make(node.id, f"gpu{gpu.index}", gpus=[gpu.index], pools=["gpu"])
        for gpu in sorted(node.gpus, key=lambda gpu: gpu.index)
    ]
    count = max(cpu_units, 0 if units else 1)
    units += [ComputeUnit.make(node.id, f"cpu{position}", pools=["cpu"]) for position in range(count)]
    return units
