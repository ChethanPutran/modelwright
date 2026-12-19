"""A step's resource samples as the ``StepResourceUsage`` contract: the samples, the device limits, and markers.

Markers are the step's start, each epoch boundary its chart points show, and where it failed. Limits are the total GPU
memory and RAM of the machine the step ran on, from its recorded placement (``compute.metering``); a step recorded
before placements existed falls back to this machine in ``local`` mode and to null with remote workers.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any

import psutil

from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.execution.gpus import gpu_devices
from backend.core.pipeline.step_resources.store import StepResourceStore
from backend.core.platform.config import settings

GIB = 1024**3
LOCAL_BACKEND = "local"


def _limits(placement: dict[str, Any] | None = None) -> dict[str, float | None]:
    if placement:
        gpus = placement.get("gpus") or []
        return {
            "gpu_memory_gb": round(sum(float(g.get("memory_gb") or 0) for g in gpus), 1) if gpus else None,
            "ram_gb": placement.get("ram_gb"),
        }
    if settings.ORCHESTRATION_BACKEND != LOCAL_BACKEND:
        return {"gpu_memory_gb": None, "ram_gb": None}
    devices = gpu_devices(torch_fallback=False)
    return {
        "gpu_memory_gb": round(sum(d.memory_total_gb for d in devices), 1) if devices else None,
        "ram_gb": round(psutil.virtual_memory().total / GIB, 1),
    }


def markers(step: dict[str, Any], samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Start, epoch boundaries (from the step's chart points) and the failure point."""
    out = [{"step": 0, "label": "start"}] if samples else []
    last_epoch = 0
    for point in step.get(METRIC_SERIES_KEY) or []:
        epoch, at = point.get("epoch"), point.get("step")
        if not isinstance(epoch, (int, float)) or not isinstance(at, (int, float)):
            continue
        done = math.floor(float(epoch) + 1e-9)
        if done > last_epoch:
            out.append({"step": int(at), "label": f"epoch {done}"})
            last_epoch = done
    if step.get("status") == "failed":
        reached = [s["step"] for s in samples if isinstance(s.get("step"), (int, float))]
        if reached:
            out.append({"step": int(max(reached)), "label": f"failed at step {int(max(reached))}"})
    return out


async def step_usage(store: StepResourceStore, execution_id: str, step: dict[str, Any]) -> dict[str, Any]:
    """``StepResourceUsage`` of one step of a run (``step`` is its snapshot)."""
    node_id = str(step.get("node_id") or "")
    samples = await store.samples(execution_id, node_id)
    completed = step.get("status") == "completed"
    reached = [s["step"] for s in samples if isinstance(s.get("step"), (int, float))]
    return {
        "node_id": node_id,
        "samples": [{**s, "step": int(s["step"]) if s.get("step") is not None else None} for s in samples],
        "limits": await asyncio.to_thread(_limits, step.get("placement")),
        "markers": markers(step, samples),
        # How many steps a step was set to run is known only once it ran them all (max_steps is only a cap).
        "steps_total": int(max(reached)) if completed and reached else None,
    }
