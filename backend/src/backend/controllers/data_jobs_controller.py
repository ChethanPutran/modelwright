"""Data jobs (ISS-0200): a Hub import, labeling suggestions or saving labels → a typed job → a one-step run in the
job's project. The data services start them through this controller (``JobStarter``); progress, pause and stop are
those of any run (``/jobs/{job_id}/...``, ``/pipelines/executions/...``)."""

import logging
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.controllers.base_controller import BaseController

logger = logging.getLogger(__name__)


class DataJobsController(BaseController):
    """Registers a data job with the orchestrator and starts its run."""

    async def start_data_job(
        self, config: BaseModel, name: str, project_id: str, user_id: str | None, job_id: str | None = None
    ) -> dict[str, Any]:
        """Register the job of ``config`` and start its run; returns ``job_id`` and ``execution_id``."""
        job = JobFactory.create_data_job(config, user_id=user_id, **({"job_id": UUID(job_id)} if job_id else {}))
        job.metadata["project_id"] = project_id
        job.metadata["display_name"] = name
        metadata = JobFactory.create_job_metadata(
            name=name,
            node_type=NodeType(job.job_type.value),
            job=job,
            description=name,
            config={"retry_policy": {"max_retries": 0}},
        )
        self.orchestrator.register_job(job, metadata)
        started = await self.orchestrator.execute_job(job.job_id, project_id=project_id)
        if started.get("status") == "error":
            raise RuntimeError(f"{name} did not start: {started.get('error')}")
        logger.info("Data job %s (%s) started in project %s", job.job_id, job.job_type.value, project_id)
        return {"job_id": str(job.job_id), "execution_id": started.get("execution_id")}

    async def stop_data_job(self, job_id: str) -> bool:
        """Stop a data job that is still running; False when it is not (finished, unknown)."""
        return await self.orchestrator.stop_job_if_running(UUID(job_id))

    async def add_job(self, **kwargs: Any) -> dict[str, Any]:
        """``start_data_job`` with keyword arguments (the controllers' common entry point)."""
        return await self.start_data_job(**kwargs)
