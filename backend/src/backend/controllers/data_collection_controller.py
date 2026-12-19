"""Data collection jobs: request → job → orchestrator."""

import logging
from typing import Any

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.config.config_provider import DataCollectionConfig
from backend.controllers.base_controller import BaseController
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


class DataCollectionController(BaseController):
    """Controller for data collection operations"""
    JOB_TYPE = "data_collection"
    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        super().__init__(orchestrator)

    async def add_job(
        self,
        *,
        config: DataCollectionConfig,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        **kwargs: Any
    ) -> dict[str, Any]:
        """
        Start a new data collection job
        
        Args:
            source: Data source (web, books, etc.)
            topic: Topic to collect
            search_engine: Search engine for web crawling
            limit: Maximum number of documents
            config: Additional configuration
            user_id: User ID
            tags: Optional tags for categorization
            **kwargs: Additional keyword arguments
        """

        try:
            # Create data collection job
            job = JobFactory.create_data_collection_job(data_collection_config=config,**kwargs)
            metadata = JobFactory.create_job_metadata(
                name="Data Collection", 
                node_type=NodeType.DATA_INGESTION,
                job=job,
                description=f"Collecting data from {config.source} on topic {config.topic}",
                config={},
                tags=tags or [])

            return await self.register(job, metadata, auto_execute=auto_execute)

            
        except Exception as e:
            logger.error(f"Failed to start data collection job: {e}")
            raise
    
    