"""Deployment jobs: request → job → orchestrator."""

import logging
from typing import Any

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.config.config_provider import DeploymentConfig
from backend.controllers.base_controller import BaseController
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


class DeploymentController(BaseController):
    """Controller for model deployment operations"""
    JOB_TYPE = "deployment"

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        super().__init__(orchestrator)
    
    async def add_job(
        self,
        *,
        config: DeploymentConfig,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        **kwargs: Any
    ) -> dict[str, Any]:
        """
        Start a deployment job
        
        Args:
            model_path: Path to the model to deploy
            serving_framework: Framework for serving (torchserve, tensorflow-serving, onnx)
            deployment_target: Deployment target (local, cloud, edge)
            config: Deployment configuration
            user_id: User ID
            tags: Optional tags for categorization
        
        Returns:
            Job information
        """
        
        try:
            
            # Create job using factory
            job = JobFactory.create_deployment_job(
                deployment_config=config,
                user_id=user_id,
                tags=list(tags or []),
                **kwargs
            )
            metadata = JobFactory.create_job_metadata(
                name="Deployment model", 
                node_type=NodeType.MODEL_DEPLOYMENT,
                job=job,
                description=f"Deploying model {config.model_path} using {config.serving_framework}",
                config={},
                tags=tags or [])

            return await self.register(job, metadata, auto_execute=auto_execute)

        except Exception as e:
            logger.error(f"Failed to start deployment job: {e}")
            raise
    
    