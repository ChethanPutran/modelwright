"""Fine-tuning stage config: the single source of its defaults and limits."""

from dataclasses import dataclass
from typing import Any

from pydantic import Field

from backend.core.engines.ml.training.finetuning_methods import AlignmentSettings


@dataclass
class FinetuningParameters:
    """Fine-tuning specific configuration"""
    
    # Fine-tuning strategy
    strategy: str = "full"  # full, lora, adapter, prefix_tuning
    
    # LoRA specific
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: list[str] | None = None
    
    # Adapter specific
    adapter_bottleneck_size: int = 64
    
    # Prefix tuning specific
    prefix_length: int = 10
    prefix_projection: bool = True
    
    def __post_init__(self) -> None:
        if self.lora_target_modules is None:
            self.lora_target_modules = ['q_proj', 'v_proj']

class FinetuningConfig(AlignmentSettings):
    """Fine-tuning configuration model; ``method`` and what the preference methods need come from ``AlignmentSettings``"""
    strategy_type: str = Field(default="lora", description="What trains: lora, full, qlora, prompt_tuning or prefix_tuning")
    task_type: str = Field(default="classification", description="Task type (classification, regression, generation)")
    max_length: int = Field(default=128, ge=16, le=4096, description="Tokens per training block")
    batch_size: int = Field(default=4, ge=1, le=128, description="Batch size for fine-tuning")
    max_steps: int = Field(default=100, ge=0, description="Cap on optimisation steps (0 = epochs decide)")
    lora_r: int = Field(default=8, ge=1, le=256)
    lora_alpha: int = Field(default=16, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0, le=0.9)
    virtual_tokens: int = Field(
        default=20, ge=1, le=512, description="Prompt and prefix tuning: learned positions put before every text"
    )
    unfreeze_every: int = Field(
        default=0, ge=0, description="Full fine-tuning: start with the last block and open one more every N steps (0 = train all from the start)"
    )
    gradient_checkpointing: bool = Field(
        default=False, description="Recompute activations in the backward pass: much less memory, about a third slower"
    )
    lora_target_modules: list[str] = Field(default_factory=list, description="Empty = detect attention projections")
    sample_prompts: list[str] = Field(default_factory=list)
    seed: int = Field(default=42)
    learning_rate: float = Field(default=2e-4, ge=1e-6, le=1e-2, description="Learning rate for fine-tuning")
    num_epochs: int = Field(default=3, ge=1, le=100, description="Number of epochs for fine-tuning")
    checkpoint_steps: int = Field(default=0, ge=0, description="Save a checkpoint every N steps (0 = only when the step is stopped)")
    save_total_limit: int = Field(default=2, ge=1, le=50, description="Checkpoints kept while training, when the project has no retention policy")
    additional_params: FinetuningParameters = Field(default=FinetuningParameters(), description="Additional parameters for fine-tuning")
    metrics: dict[str, Any] = Field(default_factory=dict)
    trainable_params: int | None = None
    output_model_path: str | None = None
