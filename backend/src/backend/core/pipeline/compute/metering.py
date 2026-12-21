"""Where a step ran and what it used (ISS-0185, ISS-0091): the metering wrapper around every stage handler.

``with_metering`` wraps a stage handler's ``execute`` wherever it runs (the API process in local mode, a shared-memory
worker otherwise), like ``with_artifacts``. Around each step it

- records the **placement** in ``job.metadata["placement"]``: the machine and worker, the machine's RAM, and the GPUs
  the step could use (the devices this process sees: all NVML devices, narrowed by ``CUDA_VISIBLE_DEVICES``). Only
  model steps (``GPU_STEP_TYPES``) record GPUs; collecting, cleaning or deploying is not GPU work;
- samples GPU memory and utilisation, CPU and RAM while a pipeline step runs (``step_resources.ResourceSampler``)
  and keeps the peaks in ``job.metadata["resource_peak"]``.

The executor copies both onto the pipeline node, so the run snapshot keeps them; the cost report meters GPU-hours
from them (``costs``). A step counts every GPU it could see for its whole wall-clock time: allocation, not
utilisation (d15 §7), because the trainers do not report which device they actually used.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

import psutil

from backend.common.enums import NodeType
from backend.core.pipeline.compute.hardware import machine_id as host_machine_id
from backend.core.pipeline.execution.gpus import GpuDevice, gpu_devices

logger = logging.getLogger(__name__)

PLACEMENT_KEY = "placement"
GPU_SHARE_ENV = "MW_GPU_MEMORY_FRACTION"  # set by the node agent for a unit on a shared GPU
PEAK_KEY = "resource_peak"
METERING_KEYS = (PLACEMENT_KEY, PEAK_KEY)
GIB = 1024**3
VISIBLE_DEVICES_ENV = "CUDA_VISIBLE_DEVICES"
GPU_STEP_TYPES = frozenset(
    t.value
    for t in (
        NodeType.MODEL_TRAINING,
        NodeType.MODEL_FINETUNING,
        NodeType.MODEL_EVALUATION,
        NodeType.OPTIMIZATION,
        NodeType.BATCH_INFERENCE,
        NodeType.MODEL_GRAPH,
    )
)


def visible_devices(devices: list[GpuDevice], visible: str | None) -> list[GpuDevice]:
    """The devices a process with ``CUDA_VISIBLE_DEVICES=visible`` can use (None or unset: all of them).

    Entries are indices into NVML's order; GPU UUIDs and MIG names are not matched, so such entries keep every
    device (over-counting rather than missing a GPU)."""
    if visible is None:
        return devices
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    if not entries or entries == ["-1"]:
        return []
    if not all(e.isdigit() for e in entries):
        return devices
    wanted = {int(e) for e in entries}
    return [d for d in devices if d.index in wanted]


def placement(
    node_type: str, machine_id: str | None = None, worker_id: str | None = None, unit_id: str | None = None
) -> dict[str, Any]:
    """Where a step of ``node_type`` runs now (blocking: NVML and /proc reads): also its compute unit and, on a GPU
    shared between units, the unit's memory fraction (``gpu_share``, the share of the GPU it is billed for, D23 §11)."""
    gpus: list[dict[str, Any]] = []
    if node_type in GPU_STEP_TYPES:
        found = visible_devices(gpu_devices(torch_fallback=False), os.environ.get(VISIBLE_DEVICES_ENV))
        gpus = [{"index": d.index, "name": d.name, "memory_gb": round(d.memory_total_gb, 1)} for d in found]
    return {
        "machine_id": machine_id or host_machine_id(),
        "worker_id": worker_id,
        "ram_gb": round(psutil.virtual_memory().total / GIB, 1),
        "gpus": gpus,
        "gpu_count": len(gpus),
        "unit_id": unit_id,
        "gpu_share": _gpu_share(),
    }


def _gpu_share() -> float | None:
    raw = os.environ.get(GPU_SHARE_ENV)
    try:
        share = float(raw) if raw else None
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number", GPU_SHARE_ENV, raw)
        return None
    return share if share is not None and 0 < share <= 1 else None


def _node_type(job: Any) -> str:
    meta = getattr(job, "metadata", None) or {}
    found = meta.get("node_type") or getattr(getattr(job, "job_type", None), "value", None)
    return str(found or "")


def with_metering(
    execute: Callable[[Any], Awaitable[Any]],
    machine_id: str | None = None,
    worker_id: str | None = None,
    unit_id: str | None = None,
) -> Callable[[Any], Awaitable[Any]]:
    """``execute`` that records the step's placement and samples its resources (see the module docstring)."""
    from backend.core.pipeline.step_resources import ResourceSampler, get_step_resource_store, step_reached

    async def run(job: Any) -> Any:
        meta = getattr(job, "metadata", None)
        if not isinstance(meta, dict):
            return await execute(job)
        try:
            meta[PLACEMENT_KEY] = await asyncio.to_thread(placement, _node_type(job), machine_id, worker_id, unit_id)
        except (OSError, psutil.Error) as exc:  # metering must never stop a step
            logger.warning("Could not record where step %s runs: %s", getattr(job, "node_id", None), exc)
        execution_id, node_id = getattr(job, "execution_id", None), getattr(job, "node_id", None)
        if not execution_id or not node_id:
            return await execute(job)
        sampler = ResourceSampler(
            get_step_resource_store(), str(execution_id), str(node_id), lambda: step_reached(meta)
        )
        try:
            async with sampler:
                return await execute(job)
        finally:
            meta[PEAK_KEY] = sampler.peak

    return run
