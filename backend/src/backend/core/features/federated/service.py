"""The Federated screen's operations and the job runner.

A job runs as one asyncio task whose rounds execute in a worker thread (``asyncio.to_thread``); each finished round is
persisted from the thread on the event loop. Pause, resume and stop are requests in ``controls`` under
``federated:{job_id}``, which the simulation reads between sites and rounds. Settings can change while the job runs and
apply from the next round.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from backend.core.engines.ml.federated import flower_backend
from backend.core.engines.ml.federated.config import (
    AGGREGATION_OPTIONS,
    LIMITS,
    MAX_SITES,
    MIN_SITES,
    PRIVACY_TOGGLES,
    FederatedConfig,
    SiteSpec,
)
from backend.core.engines.ml.federated.simulator import (
    MODEL_LABEL,
    FederatedSimulation,
    RoundResult,
    make_sites,
)
from backend.core.engines.ml.runtime.hooks import RunHooks, TrainingStopped
from backend.core.features.federated.store import LIVE_STATUSES, FederatedStore
from backend.core.pipeline.engine.control import ACTIONS, controls
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

DEFAULT_SITE_SAMPLES = 300
PRIVACY_NOTE = (
    "Simulated sites: their data is generated and split inside this server process and never leaves it. Each site "
    "trains locally and sends only a model update; secure aggregation is simulated, not cryptographic."
)


class FederatedError(ValueError):
    """A request the federated service cannot honour."""


class FederatedConflictError(FederatedError):
    """The job is in a state that does not allow the request."""


def control_key(job_id: str) -> str:
    return f"federated:{job_id}"


def options() -> dict[str, Any]:
    """Aggregation methods, limits, defaults and privacy toggles for the settings panel."""
    return {
        "aggregation": AGGREGATION_OPTIONS,
        "defaults": FederatedConfig().model_dump(),
        "limits": LIMITS,
        "privacy_toggles": PRIVACY_TOGGLES,
    }


def view(job: dict[str, Any]) -> dict[str, Any]:
    """A stored job as the screen's ``FederatedJob``."""
    return {
        "id": job["id"],
        "name": job["name"],
        "preview": False,
        "model_label": MODEL_LABEL,
        "model_graph_id": None,
        "coordinator": "this server (simulated sites)"
        if job["backend"] == "builtin"
        else "Flower simulation (this server)",
        "site_noun": "site",
        "sample_noun": "samples",
        "privacy_note": PRIVACY_NOTE,
        "status": job["status"],
        "round": job["round"],
        "settings": job["settings"],
        "epsilon_spent": job["epsilon_spent"],
        "sites": job["sites"],
        "created_at": job["created_at"],
        "as_of": datetime.now(UTC),
    }


def default_sites(count: int) -> list[SiteSpec]:
    return [SiteSpec(name=f"Site {i + 1}", local_samples=DEFAULT_SITE_SAMPLES) for i in range(count)]


class FederatedService:
    """Federated jobs of a project and the tasks that run them."""

    def __init__(self, store: FederatedStore, flower: ModuleType | None = None) -> None:
        self.store = store
        self._flower = flower
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._live: dict[str, FederatedConfig] = {}

    # --- reads ---------------------------------------------------------------------

    async def get(self, project_id: str, job_id: str) -> dict[str, Any]:
        return await self.store.get(job_id, project_id)

    async def list_jobs(self, project_id: str) -> list[dict[str, Any]]:
        return await self.store.list_jobs(project_id)

    async def rounds(self, project_id: str, job_id: str) -> list[dict[str, Any]]:
        await self.store.get(job_id, project_id)
        return await self.store.rounds(job_id)

    async def contributions(self, project_id: str, job_id: str, round_number: int) -> list[dict[str, Any]]:
        job = await self.store.get(job_id, project_id)
        names = {s["id"]: s["name"] for s in job["sites"]}
        rows = await self.store.contributions(job_id, round_number)
        return [{**r, "site_name": names.get(r["site_id"], r["site_id"]), "late_by_seconds": None} for r in rows]

    # --- writes --------------------------------------------------------------------

    async def create(
        self, project_id: str, request: dict[str, Any], created_by: str | None, start: bool = True
    ) -> dict[str, Any]:
        """Create a job and start it. ``request``: name, sites (specs) or site_count, settings, seed, backend."""
        backend = request.get("backend") or "builtin"
        if backend == "flower":
            if self._flower is None:
                flower_backend.load_flower()  # fail now, not after the 202
        config = FederatedConfig.model_validate(request.get("settings") or {})
        specs = [SiteSpec.model_validate(s) for s in request.get("sites") or []] or default_sites(
            int(request.get("site_count") or 3)
        )
        if not MIN_SITES <= len(specs) <= MAX_SITES:
            raise FederatedError(f"A job needs between {MIN_SITES} and {MAX_SITES} sites")
        sites = [
            {
                "id": f"site_{i + 1}",
                "name": s.name,
                "location": s.location,
                "status": "connected",
                "local_samples": s.local_samples,
                "last_round": None,
                "last_seen_at": None,
                "hardware": s.hardware,
            }
            for i, s in enumerate(specs)
        ]
        job = await self.store.create(
            {
                "project_id": project_id,
                "name": request["name"],
                "status": "pending",
                "settings": config.model_dump(),
                "sites": sites,
                "seed": int(request.get("seed") or 0),
                "backend": backend,
                "created_by": created_by,
                "created_at": datetime.now(UTC),
            }
        )
        if start:
            self._start(job["id"])
        return job

    async def update_settings(self, project_id: str, job_id: str, new: dict[str, Any]) -> dict[str, Any]:
        """Replace a live job's settings; they apply from the next round."""
        job = await self.store.get(job_id, project_id)
        if job["status"] not in LIVE_STATUSES:
            raise FederatedConflictError(f"The job is {job['status']}; settings can change while it is running")
        config = FederatedConfig.model_validate(new)
        if config.rounds < job["round"]:
            raise FederatedError(f"rounds cannot be lower than the {job['round']} already finished")
        self._live[job_id] = config
        return await self.store.update(job_id, {"settings": config.model_dump()})

    async def control(self, project_id: str, job_id: str, action: str) -> dict[str, Any]:
        """Pause, resume or stop a live job."""
        if action not in ACTIONS:
            raise FederatedError(f"action must be one of {', '.join(ACTIONS)}")
        job = await self.store.get(job_id, project_id)
        if job["status"] not in LIVE_STATUSES:
            raise FederatedConflictError(f"The job is already {job['status']}")
        controls.apply(control_key(job_id), action)
        running = job_id in self._tasks
        if action == "stop" and not running:
            return await self.store.update(job_id, {"status": "stopped", "ended_at": datetime.now(UTC)})
        if action == "pause":
            return await self.store.update(job_id, {"status": "paused"})
        if action == "resume" and job["status"] == "paused":
            return await self.store.update(job_id, {"status": "running"})
        return await self.store.get(job_id)

    async def wait(self, job_id: str) -> None:
        """Until the job's task ends (tests and shutdown)."""
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.wait([task])

    async def shutdown(self) -> None:
        """Cancel the running jobs' tasks; their threads stop at the next check."""
        for job_id, task in list(self._tasks.items()):
            controls.apply(control_key(job_id), "stop")
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    # --- running -------------------------------------------------------------------

    def _start(self, job_id: str) -> None:
        task = asyncio.create_task(self._run(job_id), name=f"federated-{job_id}")
        self._tasks[job_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job_id, None))

    async def _run(self, job_id: str) -> None:
        """The job's task: run the rounds in a thread, then record how it ended."""
        loop = asyncio.get_running_loop()
        try:
            job = await self.store.update(job_id, {"status": "running"})
            config = FederatedConfig.model_validate(job["settings"])
            self._live[job_id] = config
            specs = [SiteSpec(name=s["name"], local_samples=s["local_samples"]) for s in job["sites"]]
            data = make_sites(specs, job["seed"])
            key = control_key(job_id)
            hooks = RunHooks(
                report=lambda progress, message, metrics: logger.info("Federated %s: %s", job_id, message),
                control=lambda: controls.get(key),
            )
            drive = self._drive_flower if job["backend"] == "flower" else self._drive_builtin
            model = await asyncio.to_thread(drive, job_id, data, hooks, loop)
            path = await asyncio.to_thread(self._save_model, job_id, model) if model is not None else None
            await self.store.update(job_id, {"status": "completed", "ended_at": datetime.now(UTC), "model_path": path})
        except (TrainingStopped, asyncio.CancelledError) as exc:
            await self.store.update(job_id, {"status": "stopped", "ended_at": datetime.now(UTC)})
            if isinstance(exc, asyncio.CancelledError):
                raise
        except Exception as exc:
            logger.exception("Federated job %s failed", job_id)
            await self.store.update(job_id, {"status": "failed", "error": str(exc), "ended_at": datetime.now(UTC)})
        finally:
            controls.clear_prefix(control_key(job_id))
            self._live.pop(job_id, None)

    def _persist(self, job_id: str, loop: asyncio.AbstractEventLoop, result: RoundResult) -> None:
        """Called in the worker thread after a round: save it on the event loop and wait for it."""

        async def save() -> None:
            job = await self.store.get(job_id)
            now = datetime.now(UTC).isoformat()
            included = {c.site_id for c in result.contributions if c.status == "included"}
            sites = [
                {**s, "last_round": result.round, "last_seen_at": now} if s["id"] in included else s
                for s in job["sites"]
            ]
            rows = [
                {
                    "site_id": c.site_id,
                    "samples_used": c.samples_used,
                    "weight": c.weight,
                    "local_loss": c.local_loss,
                    "update_norm": c.update_norm,
                    "status": c.status,
                }
                for c in result.contributions
            ]
            await self.store.record_round(
                job_id,
                result.round,
                result.accuracy,
                result.loss,
                rows,
                {"round": result.round, "sites": sites, "epsilon_spent": result.epsilon_spent},
            )

        asyncio.run_coroutine_threadsafe(save(), loop).result()

    def _drive_builtin(
        self, job_id: str, data: list[Any], hooks: RunHooks, loop: asyncio.AbstractEventLoop
    ) -> dict[str, Any]:
        job = asyncio.run_coroutine_threadsafe(self.store.get(job_id), loop).result()
        simulation = FederatedSimulation(data, lambda: self._live[job_id], job["seed"])
        simulation.run(job["round"], hooks, lambda result: self._persist(job_id, loop, result))
        return simulation.state()

    def _drive_flower(self, job_id: str, data: list[Any], hooks: RunHooks, loop: asyncio.AbstractEventLoop) -> None:
        config = self._live[job_id]

        def on_round(number: int, accuracy: float, loss: float, epsilon: float | None) -> None:
            self._persist(job_id, loop, RoundResult(number, accuracy, loss, epsilon, []))

        flower_backend.run_flower(data, config, hooks, on_round, self._flower)

    @staticmethod
    def _save_model(job_id: str, state: dict[str, Any]) -> str:
        from safetensors.torch import save_file

        folder = Path(settings.MODEL_STORAGE_PATH) / "federated"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{job_id}.safetensors"
        save_file({k: v.contiguous() for k, v in state.items()}, str(path))
        return str(path)
