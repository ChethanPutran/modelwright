# backend/api/models.py
"""Request and response models of the HTTP API."""

from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

from backend.common.enums import JobPriority
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.engines.datasets.config import DatasetConfig
from backend.core.engines.ml.modalities.text.preprocessing_config import PreprocessingConfig
from backend.core.engines.ml.modalities.text.tokenization_config import TokenizationConfig
from backend.core.engines.ml.optimization.config import OptimizationConfig
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.engines.ml.training.finetuning_config import FinetuningConfig
from backend.core.models.config import ModelConfig
from backend.core.pipeline.engine.config import PipelineConfig

# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class RequestBase(BaseModel):
    """Base request model with common fields."""
    auto_execute: bool = Field(
        True, description="Automatically execute the job after creation"
    )
    tags: list[str] | None = Field(
        None, description="Optional tags for categorization"
    )
    user_id: str = Field(
        "system", description="User ID who triggered the request"
    )


class StartCollectionRequest(RequestBase):
    config: DataCollectionConfig = Field(
        default_factory=DataCollectionConfig,
        description="Configuration for data collection",
    )


class StartDeploymentRequest(RequestBase):
    config: DeploymentConfig = Field(
        default_factory=DeploymentConfig,
        description="Configuration for deployment",
    )


class StartTrainingRequest(RequestBase):
    dataset_config: DatasetConfig = Field(
        default_factory=DatasetConfig, description="Dataset configuration"
    )
    train_model_config: ModelConfig = Field(
        default_factory=ModelConfig, description="Model configuration"
    )
    config: TrainingConfig = Field(
        default_factory=TrainingConfig, description="Training configuration"
    )


class StartFinetuningRequest(RequestBase):
    job_id: UUID = Field(default_factory=uuid4, description="Job identifier")
    base_model_config: ModelConfig = Field(
        default_factory=ModelConfig, description="Base model configuration"
    )
    dataset_config: DatasetConfig = Field(
        default_factory=DatasetConfig, description="Dataset configuration"
    )
    config: FinetuningConfig = Field(
        default_factory=FinetuningConfig,
        description="Fine-tuning configuration",
    )


class StartOptimizationRequest(RequestBase):
    config: OptimizationConfig = Field(
        default_factory=OptimizationConfig,
        description="Optimization configuration",
    )


class StartPreprocessingRequest(RequestBase):
    config: PreprocessingConfig = Field(
        ..., description="Preprocessing configuration"
    )


class TrainTokenizerRequest(RequestBase):
    config: TokenizationConfig = Field(
        default_factory=TokenizationConfig,
        description="Additional configuration",
    )


class EncodeRequest(RequestBase):
    tokenizer_path: str = Field(..., description="Path to tokenizer")
    text: str = Field(..., description="Text to encode")
    max_length: int | None = Field(
        None, description="Maximum sequence length"
    )


class DecodeRequest(RequestBase):
    tokenizer_path: str = Field(..., description="Path to tokenizer")
    token_ids: list[int] = Field(..., description="Token IDs to decode")


class ExecutePipelineRequest(RequestBase):
    config: PipelineConfig = Field(
        default_factory=PipelineConfig,
        description="Pipeline execution configuration (may be left out when pipeline_id names a saved pipeline)",
    )
    priority: JobPriority = Field(
        JobPriority.NORMAL, description="Execution priority"
    )
    pipeline_id: str | None = Field(
        None,
        description="saved pipeline (/pipelines/definitions) the run belongs to; with an empty pipeline_json its "
        "stored document is run",
    )


class CreatePipelineJobRequest(RequestBase):
    config: PipelineConfig = Field(
        ..., description="Pipeline configuration for job creation"
    )


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class ResponseBase(BaseModel):
    """
    Base response model. `status` has a safe default so any controller
    that omits it (or that returns early with only an error message)
    still satisfies the schema.
    """
    tags: list[str] | None = Field(
        default=None, description="Optional tags for categorization"
    )
    user_id: str | None = Field(
        default=None, description="User ID who triggered the request"
    )
    status: str = Field(
        default="success",
        description="Current status of the job/request",
    )
    message: str | None = Field(
        default=None, description="Additional information about the job status"
    )
    error: str | None = Field(
        default=None, description="Error message if the job failed"
    )


class JobCreationResponse(ResponseBase):
    """Response model for job creation."""
    job_id: UUID = Field(..., description="Job identifier")
    job_type: str | None = Field(
        None,
        description="Type of the job (e.g., training, data collection)",
    )
    execution_id: str | None = Field(
        None, description="Execution ID if the job was auto-executed"
    )
    node_id: str | None = None
    progress: float | None = Field(
        None, description="Progress percentage of the job"
    )
    result: dict[str, Any] | None = None


class ExecutionStatusResponse(ResponseBase):
    """Response model for execution status."""
    # Optional: queued executions may not have an id at return time.
    execution_id: UUID | None = Field(
        None, description="Execution identifier (None while queued)"
    )
    job_id: UUID | None = Field(
        None, description="Associated job identifier"
    )
    node_id: str | None = None
    progress: float | None = Field(
        None, description="Progress percentage of the execution"
    )
    optimization: dict[str, Any] | None = Field(
        None, description="Pipeline optimization summary"
    )
    execution_plan: list[list[str]] | None = Field(
        None, description="Parallel execution plan"
    )
    generated_code_path: str | None = Field(
        None, description="Path to generated Python execution code"
    )
    result: dict[str, Any] | None = None

    @field_validator("execution_id", "job_id", mode="before")
    @classmethod
    def _coerce_uuid(cls, v: Any) -> UUID | None:
        """
        Accept UUID, str UUID, empty string, or the literal 'None' / 'null'.
        Everything that isn't a real UUID becomes Python None — this is
        what turns the previous 500 into a clean 200.
        """
        if v is None:
            return None
        if isinstance(v, UUID):
            return v
        s = str(v).strip()
        if s in ("", "None", "null", "none"):
            return None
        try:
            return UUID(s)
        except (ValueError, AttributeError, TypeError):
            return None


class JobStatusResponse(ResponseBase):
    """Response model for a single job's status."""
    job_id: UUID = Field(..., description="Job identifier")
    job_type: str | None = None
    execution_id: str | None = None
    node_id: str | None = None
    progress: float | None = None
    result: dict[str, Any] | None = None


class ListJobsResponse(ResponseBase):
    """Response model for listing jobs."""
    jobs: list[JobStatusResponse] = Field(
        ..., description="List of jobs matching the criteria"
    )


class StaticResourceResponse(ResponseBase):
    """Response model for static resource requests."""
    resource_id: str = Field(..., description="Identifier for the requested resource")
    url: str = Field(..., description="URL to access the resource")


class StatisticsResponse(ResponseBase):
    """Response model for statistics requests."""
    total_jobs: int = Field(..., description="Total number of jobs")
    completed_jobs: int = Field(..., description="Number of completed jobs")
    failed_jobs: int = Field(..., description="Number of failed jobs")
    in_progress_jobs: int = Field(..., description="Number of jobs in progress")
    cancelled_jobs: int = Field(..., description="Number of cancelled jobs")
    removed_jobs: int = Field(..., description="Number of removed jobs")
    average_duration: float | None = Field(
        None, description="Average duration of completed jobs in seconds"
    )


class MetricResponse(ResponseBase):
    """Response model for metric retrieval."""
    metric_name: str = Field(..., description="Name of the metric")
    value: Any = Field(..., description="Value of the metric")


class LogsResponse(ResponseBase):
    """Response model for logs retrieval."""
    logs: list[str] = Field(..., description="List of log entries")
    tail: int = Field(
        ..., description="Number of log lines returned from the end"
    )


class ListResourcesResponse(ResponseBase):
    """Response model for listing resources."""
    items: list[dict[str, Any]] = Field(..., description="List of resources")


class PipelineExecutionResponse(ExecutionStatusResponse):
    """Response model for pipeline execution."""
    pass


class FinetuningStatusResponse(ResponseBase):
    """Response model for fine-tuning job status."""
    pass


class FinetuningResponse(ResponseBase):
    """Response model for fine-tuning job response."""
    pass


class ValidationProblem(BaseModel):
    """One reason a run of the pipeline would be refused."""
    step_id: str | None = Field(None, description="The step it is about; None for the whole pipeline")
    step: str | None = Field(None, description="The step's name")
    field: str | None = Field(None, description="The setting it is about (dotted for a nested one)")
    message: str


class ValidationResponse(ResponseBase):
    """Response model for pipeline validation."""
    valid: bool = Field(
        ..., description="Indicates if the pipeline configuration is valid"
    )
    errors: list[str] | None = Field(
        None, description="List of validation errors if the configuration is invalid"
    )
    problems: list[ValidationProblem] = Field(
        default_factory=list, description="Every problem found, by step and setting (the same as errors, structured)"
    )
    nodes: int | None = Field(
        None, description="Number of nodes in the pipeline configuration"
    )
    edges: int | None = Field(
        None, description="Number of edges in the pipeline configuration"
    )