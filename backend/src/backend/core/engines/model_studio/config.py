"""Model Studio limits and defaults (single source for the API and the validator)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

MGIR_VERSION = "0.1.0"
GENERATOR_VERSION = "0.1.0"


class ModelStudioConfig(BaseModel):
    """Limits applied to every model graph the API accepts."""

    max_nodes: int = Field(default=2000, ge=1, description="Largest graph the validator accepts")
    max_edges: int = Field(default=8000, ge=1, description="Most edges in one definition")
    default_batch_example: int = Field(default=8, ge=1, description="Example value for the batch symbol B")
    param_bytes: int = Field(default=4, description="Bytes per parameter for estimates (fp32)")
    adam_state_bytes: int = Field(default=8, description="Optimizer state bytes per parameter (AdamW, fp32 m and v)")
    max_dry_run_elements: int = Field(
        default=50_000_000,
        ge=1,
        description="Largest single activation (elements) the CPU dry-run fallback will allocate",
    )
    custom_test_timeout_seconds: int = Field(
        default=60, ge=5, le=600, description="Wall-clock limit of a custom component's test process"
    )
    custom_test_cpu_seconds: int = Field(default=60, ge=5, le=600, description="CPU-time limit of that process")
    custom_test_memory_mb: int = Field(
        default=4096, ge=1024, description="Address-space limit of that process (PyTorch alone maps about 1 GB)"
    )
    custom_test_default_dim: int = Field(
        default=8, ge=1, le=1024, description="Test size of a port dimension other than B when none is given"
    )
    custom_test_batch: int = Field(default=2, ge=1, le=64, description="Test size of the batch symbol B")
    custom_test_max_elements: int = Field(
        default=10_000_000, ge=1, description="Largest test input (elements per port)"
    )
    custom_container_cpus: float = Field(
        default=1.0, gt=0, le=16, description="CPUs of a custom component's test container (CUSTOM_CODE_ISOLATION)"
    )
    custom_container_pids: int = Field(default=128, ge=16, le=4096, description="Process and thread limit of it")
    custom_container_tmpfs_mb: int = Field(
        default=64, ge=8, le=1024, description="Size of its only writable folder, a tmpfs at /tmp"
    )
    custom_container_start_seconds: int = Field(
        default=30, ge=0, le=300, description="Time allowed on top of the test's limit to start it and import torch"
    )
    max_inspection_batch: int = Field(default=64, ge=1, description="Largest batch the tensor inspector runs")
    max_custom_source_chars: int = Field(
        default=20_000, ge=100, description="Longest __init__ or forward source of a custom component"
    )
    live_save_seconds: float = Field(
        default=2.0, ge=0, le=300, description="Quiet time after a live edit before it is saved as a revision"
    )
    live_max_ops: int = Field(default=500, ge=1, description="Most operations in one live editing batch")
    live_recent_changes: int = Field(default=20, ge=1, description="Changes a live room keeps for its change list")
    live_log_size: int = Field(
        default=200, ge=10, description="Batches a live room remembers to rebase a stale batch; older ones are refused"
    )
    live_presence_ttl_seconds: float = Field(
        default=90.0, ge=10, description="A co-editor on another API process not heard from for this long has left"
    )


class GraphTarget(BaseModel):
    """Where a graph will run: validation passes P4 (backend) and P5 (device, precision, memory) check against it."""

    backend: Literal["torch", "onnx", "torch_int8"] = Field(
        default="torch", description="torch eager (training and serving), ONNX export, or dynamic int8 quantization"
    )
    device: Literal["auto", "cpu", "cuda"] = Field(default="auto", description="auto = CUDA when this server has it")
    precision: Literal["fp32", "bf16", "fp16"] = Field(default="fp32", description="Weights and activations")
    memory_fraction: float = Field(
        default=0.9, gt=0, le=1, description="Warn when the training estimate exceeds this share of device memory"
    )


MODEL_STUDIO = ModelStudioConfig()


class ModelGraphStageConfig(BaseModel):
    """The `model_graph` pipeline stage: pin a saved graph revision so later steps train exactly that design."""

    model_graph: str = Field(default="", description="Saved Model Studio graph id (mg_...)")
    graph_revision: str = Field(default="", description="Revision hash to pin (empty = the latest saved revision)")
    allow_warnings: bool = Field(default=True, description="Pass a graph whose validation reports only warnings")
    results: dict[str, Any] = Field(default_factory=dict, description="Filled by the step: id, revision, parameters")
