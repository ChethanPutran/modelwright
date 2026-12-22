"""Publish a model as a registered version (core/features/registry), linked to the run and step that made it."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import ReleaseJob
from backend.core.engines.ml.hub import push_folder
from backend.core.features.registry.store import RegistryNotFoundError, RegistryStore, get_registry_store
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.tenancy.projects import DEFAULT_PROJECT
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX, step_secret

logger = logging.getLogger(__name__)

MODEL_FIELD = "config.model_path"


class ReleaseHandler(BaseHandler[ReleaseJob]):
    """Adds the upstream model to the registry; the version keeps the run and the step that produced the model, so
    its recipe revision, dataset hashes and metrics are found through the run record."""

    def __init__(self, registry: RegistryStore | None = None) -> None:
        super().__init__()
        self._registry = registry

    async def execute(self, job: ReleaseJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.model_path:
                raise ValueError("A release needs a model: connect a training step before it")
            if not c.model_name:
                raise ValueError("A release needs the registered model name to add a version to")
            result = await self._release(job)
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Release failed: %s", e)
            await self._mark_failed(job, str(e))
            raise

    async def _release(self, job: ReleaseJob) -> dict[str, Any]:
        c = job.config
        registry = self._registry or get_registry_store()
        project = str(job.metadata.get("project_id") or DEFAULT_PROJECT)
        user = job.user_id or "pipeline"
        try:
            await registry.get_model(project, c.model_name)
        except RegistryNotFoundError:
            await registry.create_model(project, c.model_name, c.task, c.description or None, user)
        run = job.metadata.get("run_number")
        note = c.description or (f"Released by run #{run}" if run else "Released by a pipeline run")
        version = await registry.add_version(
            project,
            c.model_name,
            c.model_path,
            stage=c.stage or None,
            description=note,
            execution_id=str(job.execution_id) if job.execution_id else None,
            node_id=(job.metadata.get("input_nodes") or {}).get(MODEL_FIELD),
            created_by=user,
        )
        stage = f" in {version.get('stage')}" if version.get("stage") else ""
        hub: dict[str, Any] = {}
        if c.hub_repo:
            hub = await self._publish(job)
        return {
            **hub,
            "success": True,
            "released_model": c.model_path,
            "model_name": c.model_name,
            "version": version["version"],
            "stage": version.get("stage"),
            "summary": f"{c.model_name} v{version['version']}{stage}",
            "stats": {"version": version["version"]},
        }

    async def _publish(self, job: ReleaseJob) -> dict[str, Any]:
        """Upload the model folder to the Hub repository of the step (after it was registered, so a failed upload
        leaves a registered version and a clear error)."""
        c = job.config
        if not c.hub_token:
            raise ValueError("Publishing to the Hub needs 'Hub token': a secret holding a token with write access")
        token = step_secret(c.hub_token.removeprefix(REFERENCE_PREFIX))
        note = f"{c.model_name} · {c.description}" if c.description else f"Released {c.model_name}"
        await self._report(job, 80, f"Uploading to the Hub: {c.hub_repo}")
        url = await asyncio.to_thread(
            push_folder, c.hub_repo, Path(c.model_path), token, "model", c.hub_private, note
        )
        return {"hub_url": url, "hub_repo": c.hub_repo}
