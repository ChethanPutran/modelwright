"""Job models (one per job type) and JobFactory, which builds jobs and their metadata."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from backend.core.engines.datasets.data_job_configs import (
    HubImportConfig,
    LabelingSuggestionsConfig,
    LabelingVersionConfig,
    WaitForLabelsConfig,
)
from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.engines.ml.hub_config import DatasetPublishConfig
from backend.core.engines.ml.inference.config import BatchInferenceConfig
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.ml.serving.release_config import ReleaseConfig
from backend.core.engines.model_studio.config import ModelGraphStageConfig
from backend.core.engines.runs.plugin_stage_config import PluginStageConfig

from ..config.config_provider import (
    DataCollectionConfig,
    DatasetConfig,
    DeploymentConfig,
    EvaluationConfig,
    FinetuningConfig,
    ModelConfig,
    OptimizationConfig,
    PipelineConfig,
    PreprocessingConfig,
    TokenizationConfig,
    TrainingConfig,
)
from .enums import JobPriority, JobStatus, JobType, NodeType


def _utcnow() -> datetime:
    """Single source of truth for timestamps. Always aware, always UTC."""
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Base job
# ---------------------------------------------------------------------------

class BaseJob(BaseModel):
    """Base job class with common functionality."""

    job_id: UUID = Field(default_factory=uuid4)
    job_type: JobType = Field(default=JobType.DATA_PROCESSING)
    status: JobStatus = Field(default=JobStatus.PENDING)
    priority: JobPriority = Field(default=JobPriority.NORMAL)
    progress: float = Field(default=0.0)

    # All timestamps are aware UTC — consistent across naive/aware callers
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)

    # Identity / linkage
    execution_id: UUID | None = Field(default=None)
    pipeline_id: UUID | None = Field(default=None)
    node_id: str | None = Field(default=None)
    user_id: str | None = Field(default=None)

    # Result & error
    result: dict[str, Any] | None = Field(default=None)
    error: str | None = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)

    # Retry policy
    retry_count: int = Field(default=0)
    max_retries: int = Field(default=3)
    retry_policy: dict[str, Any] = Field(
        default_factory=lambda: {"retries": 3, "delay_seconds": 5}
    )

    tags: list[str] = Field(default_factory=list)

    # ---------------- Mutators ----------------

    def update_progress(self, progress: float) -> None:
        """Update job progress (0.0 to 100.0)."""
        self.progress = max(0.0, min(100.0, progress))
        self.updated_at = _utcnow()

    def mark_started(self) -> None:
        self.status = JobStatus.RUNNING
        self.started_at = _utcnow()
        self.updated_at = _utcnow()

    def mark_completed(self, result: dict[str, Any]) -> None:
        self.status = JobStatus.COMPLETED
        self.completed_at = _utcnow()
        self.updated_at = _utcnow()
        self.result = result
        self.progress = 100.0

    def mark_failed(self, error: str) -> None:
        self.status = JobStatus.FAILED
        self.error = error
        self.completed_at = _utcnow()
        self.updated_at = _utcnow()

    def mark_cancelled(self) -> None:
        self.status = JobStatus.CANCELLED
        self.completed_at = _utcnow()
        self.updated_at = _utcnow()

    def mark_removed(self) -> None:
        self.status = JobStatus.REMOVED
        self.completed_at = _utcnow()
        self.updated_at = _utcnow()

    def increment_retry(self) -> None:
        self.retry_count += 1
        if self.retry_count >= self.max_retries:
            self.status = JobStatus.FAILED
        else:
            self.status = JobStatus.RETRYING
        self.updated_at = _utcnow()


# ---------------------------------------------------------------------------
# Concrete jobs
# ---------------------------------------------------------------------------

class PipelineJob(BaseJob):
    """Pipeline job that can contain multiple sub-jobs."""
    job_type: JobType = JobType.INFERENCE   # consider adding JobType.PIPELINE
    config: PipelineConfig = Field(default_factory=PipelineConfig)


class DataCollectionJob(BaseJob):
    job_type: JobType = JobType.DATA_COLLECTION
    config: DataCollectionConfig = Field(default_factory=DataCollectionConfig)


class PreprocessingJob(BaseJob):
    job_type: JobType = JobType.DATA_PROCESSING
    config: PreprocessingConfig = Field(default_factory=PreprocessingConfig)


class TokenizationJob(BaseJob):
    job_type: JobType = JobType.TOKENIZATION
    config: TokenizationConfig = Field(default_factory=TokenizationConfig)


class FeaturizeJob(BaseJob):
    job_type: JobType = JobType.FEATURIZE
    config: FeaturizeConfig = Field(default_factory=FeaturizeConfig)


class TrainingJob(BaseJob):
    job_type: JobType = JobType.TRAINING
    train_model_config: ModelConfig = Field(
        default_factory=lambda: ModelConfig(model_name="", tokenizer="")
    )
    dataset_config: DatasetConfig = Field(default_factory=DatasetConfig)
    config: TrainingConfig = Field(default_factory=TrainingConfig)


class FinetuningJob(BaseJob):
    job_type: JobType = JobType.FINETUNING
    config: FinetuningConfig = Field(default_factory=FinetuningConfig)
    base_model_config: ModelConfig = Field(
        default_factory=lambda: ModelConfig(model_name="", tokenizer="")
    )
    dataset_config: DatasetConfig = Field(default_factory=DatasetConfig)


class OptimizationJob(BaseJob):
    job_type: JobType = JobType.OPTIMIZATION
    config: OptimizationConfig = Field(default_factory=OptimizationConfig)


class DeploymentJob(BaseJob):
    job_type: JobType = JobType.DEPLOYMENT
    config: DeploymentConfig = Field(default_factory=DeploymentConfig)


class EvaluationJob(BaseJob):
    job_type: JobType = JobType.EVALUATION
    config: EvaluationConfig = Field(default_factory=EvaluationConfig)


class BatchInferenceJob(BaseJob):
    job_type: JobType = JobType.BATCH_INFERENCE
    config: BatchInferenceConfig = Field(default_factory=BatchInferenceConfig)


class ModelGraphJob(BaseJob):
    job_type: JobType = JobType.MODEL_GRAPH
    config: ModelGraphStageConfig = Field(default_factory=ModelGraphStageConfig)


class DataPipelineJob(BaseJob):
    """A data-pipeline build: one saved revision written as a new dataset version (core/features/data_pipelines)."""

    job_type: JobType = JobType.DATA_PIPELINE
    config: DataPipelineBuildConfig = Field(default_factory=DataPipelineBuildConfig)
    max_retries: int = Field(0)  # a build is not retried: a failure is in the data or the graph


class PluginStageJob(BaseJob):
    """A step of a stage a plugin adds (core/features/stages/plugin_stage.py)."""

    job_type: JobType = JobType.PLUGIN_STAGE
    config: PluginStageConfig


class ReleaseJob(BaseJob):
    """Publish a model as a registered version (core/features/stages/release.py)."""

    job_type: JobType = JobType.RELEASE
    config: ReleaseConfig = Field(default_factory=ReleaseConfig)
    max_retries: int = Field(0)  # a second attempt could register the same model twice


class DatasetPublishJob(BaseJob):
    """Upload a dataset to a Hugging Face Hub repository (core/features/stages/dataset_publish.py)."""

    job_type: JobType = JobType.DATASET_PUBLISH
    config: DatasetPublishConfig = Field(default_factory=DatasetPublishConfig)
    max_retries: int = Field(0)  # an upload is resumable by running the step again, not by a silent retry


class DatasetImportJob(BaseJob):
    """A Hub import (core/features/data_sources), started from the Data sources screen (ISS-0200)."""

    job_type: JobType = JobType.DATASET_IMPORT
    config: HubImportConfig = Field(default_factory=HubImportConfig)
    max_retries: int = Field(0)  # the user starts it again; a retry would download everything again


class LabelingSuggestionsJob(BaseJob):
    """Scoring a labeling task's items with its suggestion model (plugins/modelwright-labeling, ISS-0200)."""

    job_type: JobType = JobType.LABELING_SUGGESTIONS
    config: LabelingSuggestionsConfig = Field(default_factory=LabelingSuggestionsConfig)
    max_retries: int = Field(0)


class WaitForLabelsJob(BaseJob):
    """A pipeline step that waits for people to label (core/features/stages/data_jobs.py)."""

    job_type: JobType = JobType.WAIT_FOR_LABELS
    config: WaitForLabelsConfig = Field(default_factory=WaitForLabelsConfig)
    max_retries: int = Field(0)  # waiting does not fail by chance


class LabelingVersionJob(BaseJob):
    """Saving a labeling task's labels as a new dataset version (plugins/modelwright-labeling, ISS-0200)."""

    job_type: JobType = JobType.LABELING_DATASET_VERSION
    config: LabelingVersionConfig = Field(default_factory=LabelingVersionConfig)
    max_retries: int = Field(0)


# Data job config -> its job class (the data jobs controller picks the job from the config it is given).
DATA_JOB_CLASSES: dict[type[BaseModel], type[BaseJob]] = {
    HubImportConfig: DatasetImportJob,
    LabelingSuggestionsConfig: LabelingSuggestionsJob,
    LabelingVersionConfig: LabelingVersionJob,
}


# ---------------------------------------------------------------------------
# Priority mapping
# ---------------------------------------------------------------------------

PRIORITY_MAP = {
    JobType.DATA_COLLECTION: JobPriority.CRITICAL,
    JobType.DATA_PROCESSING: JobPriority.HIGH,
    JobType.TRAINING: JobPriority.HIGH,
    JobType.FINETUNING: JobPriority.NORMAL,
    JobType.OPTIMIZATION: JobPriority.NORMAL,
    JobType.DEPLOYMENT: JobPriority.LOW,
    JobType.EVALUATION: JobPriority.NORMAL,
    JobType.TOKENIZATION: JobPriority.LOW,
    JobType.FEATURIZE: JobPriority.HIGH,
    JobType.INFERENCE: JobPriority.BACKGROUND,
    JobType.BATCH_INFERENCE: JobPriority.NORMAL,
    JobType.MODEL_GRAPH: JobPriority.HIGH,
    JobType.DATA_PIPELINE: JobPriority.HIGH,
    JobType.RELEASE: JobPriority.NORMAL,
    JobType.DATASET_PUBLISH: JobPriority.NORMAL,
    JobType.DATASET_IMPORT: JobPriority.NORMAL,
    JobType.LABELING_SUGGESTIONS: JobPriority.NORMAL,
    JobType.LABELING_DATASET_VERSION: JobPriority.HIGH,
}


# ---------------------------------------------------------------------------
# Job factory
# ---------------------------------------------------------------------------

_RESOURCE_MAP: dict[JobType, dict[str, Any]] = {
    JobType.DATA_COLLECTION: {"cpu": 2, "memory": "4GB"},
    JobType.DATA_PROCESSING: {"cpu": 4, "memory": "8GB"},
    JobType.TRAINING: {"gpu": 1, "cpu": 8, "memory": "32GB"},
    JobType.FINETUNING: {"gpu": 1, "cpu": 4, "memory": "16GB"},
    JobType.OPTIMIZATION: {"gpu": 1, "cpu": 4, "memory": "16GB"},
    JobType.DEPLOYMENT: {"cpu": 2, "memory": "4GB"},
    JobType.EVALUATION: {"gpu": 1, "cpu": 4, "memory": "16GB"},
    JobType.TOKENIZATION: {"cpu": 4, "memory": "8GB"},
    JobType.FEATURIZE: {"cpu": 2, "memory": "4GB"},
    JobType.INFERENCE: {"gpu": 1, "cpu": 4, "memory": "16GB"},
    JobType.BATCH_INFERENCE: {"cpu": 4, "memory": "8GB"},
    JobType.MODEL_GRAPH: {"cpu": 1, "memory": "1GB"},
    JobType.DATA_PIPELINE: {"cpu": 2, "memory": "2GB"},
    JobType.RELEASE: {"cpu": 1, "memory": "1GB"},
    JobType.DATASET_PUBLISH: {"cpu": 1, "memory": "1GB"},
    JobType.DATASET_IMPORT: {"cpu": 1, "memory": "1GB"},
    JobType.LABELING_SUGGESTIONS: {"cpu": 2, "memory": "2GB"},
    JobType.LABELING_DATASET_VERSION: {"cpu": 1, "memory": "1GB"},
}


class JobFactory:
    """Factory for creating different types of jobs."""

    # ---------------- Metadata ----------------

    @staticmethod
    def create_job_metadata(
        name: str,
        node_type: NodeType,
        job: BaseJob,
        description: str | None = None,
        config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Generate job metadata.

        `config` was previously a mutable default `{}` — replaced with
        Optional[...] = None so we never share state between calls.
        """
        config = config or {}

        return {
            "name": name,
            "node_type": node_type,
            "retry_policy": config.get(
                "retry_policy", {"retries": 3, "delay_seconds": 5}
            ),
            "position": config.get("position", (0, 0)),
            "description": description or "",
            "tags": tags or [],
            # Resources now come from the job's own type, not a hardcoded one.
            "resources": JobFactory.get_required_job_resource(job.job_type),
            "metadata": config.get("metadata", {}),
        }

    @staticmethod
    def get_required_job_resource(job_type: JobType) -> dict[str, Any]:
        """Get required resources for a given job type."""
        return _RESOURCE_MAP.get(job_type, {"cpu": 2, "memory": "4GB"})

    # ---------------- Job creators ----------------

    @staticmethod
    def create_data_collection_job(
        data_collection_config: DataCollectionConfig,
        **kwargs: Any,
    ) -> DataCollectionJob:
        return DataCollectionJob(
            config=data_collection_config,
            priority=PRIORITY_MAP.get(JobType.DATA_COLLECTION, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_preprocessing_job(
        preprocessing_config: PreprocessingConfig | None = None,
        **kwargs: Any,
    ) -> PreprocessingJob:
        # Field(...) is a Pydantic construct, not a Python function default.
        if preprocessing_config is None:
            preprocessing_config = PreprocessingConfig()

        return PreprocessingJob(
            config=preprocessing_config,
            priority=PRIORITY_MAP.get(JobType.DATA_PROCESSING, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_training_job(
        training_config: TrainingConfig,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        **kwargs: Any,
    ) -> TrainingJob:
        return TrainingJob(
            train_model_config=model_config,
            dataset_config=dataset_config,
            config=training_config,
            priority=PRIORITY_MAP.get(JobType.TRAINING, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_finetuning_job(
        finetune_config: FinetuningConfig,
        base_model_config: ModelConfig,
        dataset_config: DatasetConfig,
        **kwargs: Any,
    ) -> FinetuningJob:
        return FinetuningJob(
            config=finetune_config,
            base_model_config=base_model_config,
            dataset_config=dataset_config,
            priority=PRIORITY_MAP.get(JobType.FINETUNING, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_optimization_job(
        optimization_config: OptimizationConfig,
        **kwargs: Any,
    ) -> OptimizationJob:
        return OptimizationJob(
            config=optimization_config,
            priority=PRIORITY_MAP.get(JobType.OPTIMIZATION, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_deployment_job(
        deployment_config: DeploymentConfig,
        **kwargs: Any,
    ) -> DeploymentJob:
        return DeploymentJob(
            config=deployment_config,
            priority=PRIORITY_MAP.get(JobType.DEPLOYMENT, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_tokenization_job(
        tokenization_config: TokenizationConfig,
        **kwargs: Any,
    ) -> TokenizationJob:
        return TokenizationJob(
            config=tokenization_config,
            priority=PRIORITY_MAP.get(JobType.TOKENIZATION, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_featurize_job(
        featurize_config: FeaturizeConfig,
        **kwargs: Any,
    ) -> FeaturizeJob:
        return FeaturizeJob(
            config=featurize_config,
            priority=PRIORITY_MAP.get(JobType.FEATURIZE, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_evaluation_job(
        evaluation_config: EvaluationConfig,
        **kwargs: Any,
    ) -> EvaluationJob:
        return EvaluationJob(
            config=evaluation_config,
            priority=PRIORITY_MAP.get(JobType.EVALUATION, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_batch_inference_job(
        batch_inference_config: BatchInferenceConfig,
        **kwargs: Any,
    ) -> BatchInferenceJob:
        return BatchInferenceJob(
            config=batch_inference_config,
            priority=PRIORITY_MAP.get(JobType.BATCH_INFERENCE, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_model_graph_job(
        model_graph_config: ModelGraphStageConfig,
        **kwargs: Any,
    ) -> ModelGraphJob:
        return ModelGraphJob(
            config=model_graph_config,
            priority=PRIORITY_MAP.get(JobType.MODEL_GRAPH, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_data_pipeline_job(
        data_pipeline_config: DataPipelineBuildConfig,
        **kwargs: Any,
    ) -> DataPipelineJob:
        return DataPipelineJob(
            config=data_pipeline_config,
            priority=PRIORITY_MAP.get(JobType.DATA_PIPELINE, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_release_job(release_config: ReleaseConfig, **kwargs: Any) -> ReleaseJob:
        return ReleaseJob(
            config=release_config, priority=PRIORITY_MAP.get(JobType.RELEASE, JobPriority.NORMAL), **kwargs
        )

    @staticmethod
    def create_dataset_publish_job(dataset_publish_config: DatasetPublishConfig, **kwargs: Any) -> DatasetPublishJob:
        return DatasetPublishJob(
            config=dataset_publish_config,
            priority=PRIORITY_MAP.get(JobType.DATASET_PUBLISH, JobPriority.NORMAL),
            **kwargs,
        )

    @staticmethod
    def create_wait_for_labels_job(wait_for_labels_config: WaitForLabelsConfig, **kwargs: Any) -> WaitForLabelsJob:
        return WaitForLabelsJob(config=wait_for_labels_config, **kwargs)

    @staticmethod
    def create_data_job(config: BaseModel, **kwargs: Any) -> BaseJob:
        """The job of a data job config (``DATA_JOB_CLASSES``); KeyError for another config."""
        job_cls = DATA_JOB_CLASSES[type(config)]
        job_type = job_cls.model_fields["job_type"].default
        priority = PRIORITY_MAP.get(job_type, JobPriority.NORMAL)
        return job_cls.model_validate({"config": config, "priority": priority, **kwargs})

    @staticmethod
    def create_pipeline_job(
        pipeline_config: PipelineConfig,
        **kwargs: Any,
    ) -> PipelineJob:
        return PipelineJob(
            config=pipeline_config,
            priority=PRIORITY_MAP.get(JobType.INFERENCE, JobPriority.BACKGROUND),
            **kwargs,
        )