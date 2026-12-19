"""Sampling GPU memory and utilisation, CPU and RAM while a step runs (the FailedRun screen's resource chart).

``ResourceSampler`` is an async context manager a handler wraps around its work: every ``SAMPLE_EVERY_SECONDS`` it
measures the process the step runs in and the machine's GPUs, and stores the sample with the training step reached
(from the step's progress reports). What a sample measures:

- ``ram_gb``: resident memory of the process running the step (the API process in local mode, a worker in
  ``shared_memory`` mode); other steps running in the same process are included.
- ``cpu_percent``: CPU time of that process since the previous sample, as a share of all cores (0-100).
- ``gpu_memory_gb`` / ``gpu_util``: memory used on all GPUs and their mean utilisation, as the driver reports them
  (every process on the GPU counts); null without a GPU.

A store failure is logged once and ends the sampling; the step itself is never affected. ``peak`` keeps the highest
RAM and GPU memory measured (RunStep ``memory_used_gb``, ISS-0091), stored or not.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

import psutil
from sqlalchemy.exc import SQLAlchemyError

from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.execution.gpus import gpu_devices
from backend.core.pipeline.step_resources.store import StepResourceStore

logger = logging.getLogger(__name__)

SAMPLE_EVERY_SECONDS = 5.0
GIB = 1024**3
PEAK_FIELDS = ("ram_gb", "gpu_memory_gb")


def measure(process: psutil.Process) -> dict[str, float | None]:
    """One measurement of ``process`` and the GPUs (blocking: NVML and /proc reads)."""
    devices = gpu_devices(torch_fallback=False)
    utilisation = [d.utilization_percent for d in devices if d.utilization_percent is not None]
    cores = psutil.cpu_count() or 1
    return {
        "ram_gb": round(process.memory_info().rss / GIB, 3),
        "cpu_percent": round(min(100.0, process.cpu_percent(interval=None) / cores), 1),
        "gpu_memory_gb": round(sum(d.memory_used_gb for d in devices), 3) if devices else None,
        "gpu_util": round(sum(utilisation) / len(utilisation), 1) if utilisation else None,
    }


def step_reached(metadata: dict[str, Any]) -> float | None:
    """The training step a job has reported reaching: its live status metrics, else its last chart point."""
    live = (metadata.get("stage_status") or {}).get("metrics") or {}
    for value in (live.get("step"), *(p.get("step") for p in reversed(metadata.get(METRIC_SERIES_KEY) or []))):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


class ResourceSampler:
    """Samples while the ``async with`` block runs, plus once at its end."""

    def __init__(
        self,
        store: StepResourceStore,
        execution_id: str,
        node_id: str,
        step_of: Callable[[], float | None],
        interval_seconds: float = SAMPLE_EVERY_SECONDS,
    ) -> None:
        self.store = store
        self.execution_id = execution_id
        self.node_id = node_id
        self.step_of = step_of
        self.interval_seconds = interval_seconds
        self._process = psutil.Process()
        self._task: asyncio.Task[None] | None = None
        self._failed = False
        self._store_failed = False
        self.peak: dict[str, float | None] = dict.fromkeys(PEAK_FIELDS)

    def _keep_peak(self, values: dict[str, float | None]) -> None:
        for name in PEAK_FIELDS:
            value, highest = values.get(name), self.peak[name]
            if value is not None and (highest is None or value > highest):
                self.peak[name] = value

    async def sample(self) -> None:
        """Measure one sample, keep the peaks and store it (measuring stops after a measurement failure, storing
        after a store failure)."""
        if self._failed:
            return
        try:
            values = await asyncio.to_thread(measure, self._process)
        except (OSError, psutil.Error) as exc:
            self._failed = True
            logger.warning("Resource sampling of %s/%s stopped: %s", self.execution_id, self.node_id, exc)
            return
        self._keep_peak(values)
        if self._store_failed:
            return
        try:
            await self.store.add(self.execution_id, self.node_id, datetime.now(UTC), {**values, "step": self.step_of()})
        # RuntimeError: a shared-memory worker runs each step in its own event loop, which a pooled database
        # connection made in another loop refuses; storing then stops, the step goes on.
        except (SQLAlchemyError, OSError, RuntimeError) as exc:
            self._store_failed = True
            logger.warning("Resource samples of %s/%s are no longer stored: %s", self.execution_id, self.node_id, exc)

    async def _loop(self) -> None:
        self._process.cpu_percent(interval=None)  # the first reading only starts the measurement window
        while not self._failed:
            await self.sample()
            await asyncio.sleep(self.interval_seconds)

    async def __aenter__(self) -> ResourceSampler:
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.sample()  # the last state, e.g. the memory when the step failed
