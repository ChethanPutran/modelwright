"""Batch inference jobs: request → job → orchestrator."""

import logging
from typing import Any

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.controllers.base_controller import BaseController
from backend.core.engines.ml.inference.config import BatchInferenceConfig

logger = logging.getLogger(__name__)


class BatchInferenceController(BaseController):
    """A stored model run over a dataset, with predictions written as JSONL."""
    JOB_TYPE = "batch_inference"

    async def add_job(
        self,
        *,
        config: BatchInferenceConfig | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        config = config or BatchInferenceConfig()
        job = JobFactory.create_batch_inference_job(batch_inference_config=config, user_id=user_id, tags=list(tags or []), **kwargs)
        metadata = JobFactory.create_job_metadata(
            name="Batch inference",
            node_type=NodeType.BATCH_INFERENCE,
            job=job,
            description=f"Predicting with {config.model_path or 'upstream model'}",
            config={},
            tags=tags or [],
        )
        result: dict[str, Any] = await self.register(job, metadata, auto_execute=auto_execute)
        return result
