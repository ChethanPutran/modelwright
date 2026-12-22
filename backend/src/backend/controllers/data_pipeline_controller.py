"""Data-pipeline builds: a saved revision → a build job → a one-step run in the pipeline's project."""

import logging
from typing import Any

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.controllers.base_controller import BaseController
from backend.core.features.data_pipelines import DataPipelineBuildConfig

logger = logging.getLogger(__name__)


class DataPipelineController(BaseController):
    """Starts builds; progress, pause and stop are those of any run (``/pipelines/executions/...``, ``/jobs``)."""

    JOB_TYPE = "data_pipeline"

    async def add_job(
        self,
        *,
        config: DataPipelineBuildConfig | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        title: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Register the build job and start its run; returns ``job_id`` and ``execution_id``."""
        if config is None:
            raise ValueError("A build needs the pipeline revision to run")
        job = JobFactory.create_data_pipeline_job(data_pipeline_config=config, user_id=user_id, **kwargs)
        job.metadata["project_id"] = config.project_id
        metadata = JobFactory.create_job_metadata(
            name=title or f"Build {config.pipeline_name}",
            node_type=NodeType.DATA_PIPELINE,
            job=job,
            description=f"Data pipeline {config.pipeline_name} revision {config.revision}",
            config={"retry_policy": {"max_retries": 0}},
            tags=tags or [],
        )
        self.orchestrator.register_job(job, metadata)
        result: dict[str, Any] = {"job_id": str(job.job_id), "execution_id": None}
        if auto_execute:
            started = await self.orchestrator.execute_job(
                job.job_id, project_id=config.project_id, pipeline_id=config.pipeline_id
            )
            if started.get("status") == "error":
                raise RuntimeError(f"The build did not start: {started.get('error')}")
            result["execution_id"] = started.get("execution_id")
        logger.info("Build of data pipeline %s r%s: job %s", config.pipeline_id, config.revision, job.job_id)
        return result
