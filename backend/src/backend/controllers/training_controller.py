"""Training and fine-tuning jobs: request → job → orchestrator."""

import logging
from typing import Any
from uuid import UUID

from backend.common.enums import NodeType
from backend.common.job_models import JobFactory
from backend.config.config_provider import DatasetConfig, FinetuningConfig, ModelConfig, TrainingConfig
from backend.controllers.base_controller import BaseController
from backend.core.pipeline.engine.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


class TrainingController(BaseController):
    """Controller for training and fine-tuning operations"""
    JOB_TYPE = "training"

    def __init__(self, orchestrator: PipelineOrchestrator) -> None:
        super().__init__(orchestrator)

    async def add_job(
        self,
        *,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        config: TrainingConfig,
        user_id: str | None = None,
        tags: list[str] | None = None,
        auto_execute: bool = True,
        **kwargs: Any
    ) -> dict[str, Any]:
        """Start a training job"""
        
        try:
            
            # Create job
            job = JobFactory.create_training_job(
                dataset_config=dataset_config,
                model_config=model_config,
                training_config=config)
            
            metadata = JobFactory.create_job_metadata(
                name=f"Train {model_config.model_name}", 
                node_type=NodeType.MODEL_TRAINING,
                job=job,
                description=f"Training model {model_config.model_name} on dataset {dataset_config.dataset_path}",    
                config=config.dict(),
                tags=tags or ["training"]
            )
            # Register job with orchestrator
            return await self.register(job, metadata, message="Training job created successfully", auto_execute=auto_execute)
            
        except Exception as e:
            logger.error(f"Failed to start training job: {e}")
            raise

    async def add_finetuning_job(
        self,
        base_model_config: ModelConfig,
        dataset_config: DatasetConfig,
        config: FinetuningConfig,
        user_id: str | None = None,
        tags: list[str] | None = None,
            auto_execute: bool = True,
        **kwargs: Any
    ) -> dict[str, Any]:
        """Start a fine-tuning job"""
        
        try:
            
            
            # Create job
            job = JobFactory.create_finetuning_job(
                base_model_config=base_model_config,
                dataset_config=dataset_config,
                finetune_config=config,
                **kwargs
            )
            
            metadata = JobFactory.create_job_metadata(
                name=f"Fine-tune {base_model_config.model_name}", 
                node_type=NodeType.MODEL_FINETUNING,
                job=job,
                description=f"Fine-tuning model {base_model_config.model_name} on dataset {dataset_config.dataset_path} with strategy {config.strategy_type}",    
                config=config.dict(),
                tags=tags or ["fine-tuning"]
            )
            # Register job with orchestrator
            return await self.register(job, metadata, message="Fine-tuning job created successfully", auto_execute=auto_execute)
            
        except Exception as e:
            logger.error(f"Failed to start fine-tuning job: {e}")
            raise

    async def get_job_metrics(self, job_id: str) -> dict[str, Any] | None:
        """Get training job metrics"""
        try:
            job_uuid = UUID(job_id)
            job = self._get_job(job_uuid)
            
            if not job:
                job = self.orchestrator.get_job(job_uuid)
                if not job:
                    return None
            
            return job.metrics
        
        except ValueError:
            return None
    
    async def get_job_logs(self, job_id: str) -> list[str] | None:
        """Get training job logs"""
        try:
            job_uuid = UUID(job_id)
            job = self._get_job(job_uuid)
            
            if not job:
                job = self.orchestrator.get_job(job_uuid)
                if not job:
                    return None
            
            if job.execution_id:
                logs = await self.orchestrator.get_execution_logs(job.execution_id)
                return logs
            
            return None
        
        except ValueError:
            return None

   