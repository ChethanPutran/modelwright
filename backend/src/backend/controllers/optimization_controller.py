"""Optimization jobs: request → job → orchestrator."""

import logging
from typing import Any

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.config.config_provider import OptimizationConfig
from backend.controllers.base_controller import BaseController
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


class OptimizationController(BaseController):
    """Controller for model optimization operations"""
    JOB_TYPE = "optimization"

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        super().__init__(orchestrator)
    
    async def add_job(
        self,
        *,
        config: OptimizationConfig,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        **kwargs: Any
    ) -> dict[str, Any]:
        """
        Start an optimization job
        
        Args:
            model_path: Path to the model to optimize
            optimization_type: Type of optimization (pruning, quantization, distillation)
            config: Optimization configuration
            user_id: User ID
            tags: Optional tags for categorization
        
        Returns:
            Job information
        """
        try:
            # Create job using factory
            job = JobFactory.create_optimization_job(
                optimization_config=config,
                **kwargs
            )
            metadata = JobFactory.create_job_metadata(
                name="Optimization job", 
                node_type=NodeType.OPTIMIZATION,
                job=job,
                description=f"Optimizing model. Type: {config.optimization_type}",
                config={},
                tags=tags or [])
           
            # Register job with orchestrator
            return await self.register(job, metadata, auto_execute=auto_execute)

        except Exception as e:
            logger.error(f"Failed to start optimization job: {e}")
            raise
    
   