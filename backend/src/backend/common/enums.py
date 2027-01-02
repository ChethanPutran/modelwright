"""Enums shared across the backend: node, job and execution states and types."""

from enum import Enum, StrEnum


class JobPriority(Enum):
    """Job priority levels"""
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class JobStatus(Enum):
    """Job status states"""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"
    REMOVED = "removed"



class JobType(Enum):
    """Types of jobs"""
    DATA_COLLECTION = "data_collection"
    DATA_PROCESSING = "data_processing"
    TRAINING = "training"
    FINETUNING = "finetuning"
    OPTIMIZATION = "optimization"
    EVALUATION = "evaluation"
    DEPLOYMENT = "deployment"
    TOKENIZATION = "tokenization"
    FEATURIZE = "featurize"
    INFERENCE = "inference"
    BATCH_INFERENCE = "batch_inference"
    MODEL_GRAPH = "model_graph"
    DATA_PIPELINE = "data_pipeline"
    RELEASE = "release"
    DATASET_PUBLISH = "dataset_publish"
    WAIT_FOR_LABELS = "wait_for_labels"  # holds until people have labeled (D29 §11); runs in the API process
    # Data jobs started from the data screens, not the builder (ISS-0200): one-step runs on the orchestrator.
    DATASET_IMPORT = "dataset_import"
    LABELING_SUGGESTIONS = "labeling_suggestions"
    LABELING_DATASET_VERSION = "labeling_dataset_version"
    PLUGIN_STAGE = "plugin_stage"  # every stage a plugin adds (D27 §5); the job names the stage


class ModelType(StrEnum):
    BERT = "bert"
    BART = "bart"
    GPT = "gpt"
    VIT = "vit"
    VLM = "vlm"

class FinetuningStrategy(StrEnum):
    FULL = "full"
    LORA = "lora"
    ADAPTER = "adapter"
    PREFIX_TUNING = "prefix_tuning"

class TaskType(StrEnum):
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"
    QA = "qa"
    GENERATION = "generation"

class OptimizationType(StrEnum):
    PRUNING = "pruning"
    DISTILLATION = "distillation"
    QUANTIZATION = "quantization"

class DeploymentTarget(StrEnum):
    LOCAL = "local"
    CLOUD = "cloud"
    EDGE = "edge"


class NodeType(Enum):
    DATA_INGESTION = "data_ingestion"
    DATA_PROCESSING = "data_processing"
    MODEL_TRAINING = "model_training"
    MODEL_FINETUNING = "model_finetuning"
    TOKENIZATION = "tokenization"
    FEATURIZE = "featurize"
    MODEL_EVALUATION = "model_evaluation"
    MODEL_DEPLOYMENT = "model_deployment"
    OPTIMIZATION = "optimization"
    BATCH_INFERENCE = "batch_inference"
    MODEL_GRAPH = "model_graph"
    DATA_PIPELINE = "data_pipeline"
    RELEASE = "release"
    DATASET_PUBLISH = "dataset_publish"
    WAIT_FOR_LABELS = "wait_for_labels"  # holds until people have labeled (D29 §11); runs in the API process
    DATASET_IMPORT = "dataset_import"
    LABELING_SUGGESTIONS = "labeling_suggestions"
    LABELING_DATASET_VERSION = "labeling_dataset_version"
    PLUGIN_STAGE = "plugin_stage"
    CUSTOM = "custom"
    PIPELINE_EXE = "pipeline_execution"

class NodeStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    RETRYING = "retrying"
    CANCELLED = "cancelled"

class ExecutionStatus(Enum):
    CREATED = "created"
    VALIDATING = "validating"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class ExecutionEvent(Enum):
    NODE_STARTED = "node_started"
    NODE_COMPLETED = "node_completed"
    NODE_FAILED = "node_failed"
    NODE_SKIPPED = "node_skipped"
    NODE_RETRYING = "node_retrying"
    PIPELINE_STARTED = "pipeline_started"
    PIPELINE_COMPLETED = "pipeline_completed"
    PIPELINE_FAILED = "pipeline_failed"
    PIPELINE_PAUSED = "pipeline_paused"
    PIPELINE_RESUMED = "pipeline_resumed"
    DEPLOYMENT_STARTED = "deployment_started"
    DEPLOYMENT_COMPLETED = "deployment_completed"
    DATA_INGESTION_COMPLETED = "data_ingestion_completed"
    DATA_INGESTION_FAILED = "data_ingestion_failed"
    DATA_PROCESSING_COMPLETED = "data_processing_completed"
    DATA_PROCESSING_FAILED = "data_processing_failed"
    MODEL_TRAINING_COMPLETED = "model_training_completed"
    MODEL_TRAINING_FAILED = "model_training_failed"
    MODEL_EVALUATION_COMPLETED = "model_evaluation_completed"
    MODEL_EVALUATION_FAILED = "model_evaluation_failed"
    MODEL_DEPLOYMENT_COMPLETED = "model_deployment_completed"
    MODEL_DEPLOYMENT_FAILED = "model_deployment_failed"