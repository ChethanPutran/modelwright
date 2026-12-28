"""Optimisation and distribution options shared by every trainer (single source of their defaults and limits).

``TrainingConfig`` inherits both models, so the stage catalog exposes the fields; the trainers take them as a nested
model (``extras`` / ``distributed``) instead of repeating each field.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OPTIMIZER_NAMES = ("adamw", "adam", "sgd", "rmsprop", "adagrad", "adamax", "nadam", "radam", "muon", "adafactor")
MAX_PROCESSES = 64


class OptimExtras(BaseModel):
    """Per-run optimisation extras on top of the optimizer, learning rate and schedule."""

    ema_decay: float = Field(
        default=0.0,
        ge=0,
        lt=1,
        description="Exponential moving average of the weights (0 = off); evaluation and the saved model use the average",
    )
    no_decay_bias_norm: bool = Field(
        default=False,
        description="No weight decay on biases and normalisation weights (language models always do this)",
    )
    lr_multipliers: str = Field(
        default="",
        description="Per-group learning rates: 'pattern=factor,...' matched against parameter names, e.g. 'encoder=0.1,head=1'",
    )
    deterministic: bool = Field(
        default=False,
        description="Deterministic algorithms and cuDNN flags (slower); recorded in the run",
    )


class DistributedConfig(BaseModel):
    """Multi-process training: one node with several GPUs (or CPU processes), or several nodes."""

    distributed_strategy: Literal["none", "ddp", "fsdp", "deepspeed"] = Field(
        default="none",
        description="none | ddp (replicate the model) | fsdp (shard parameters, gradients and optimizer state) | "
        "deepspeed (ZeRO; its own engine environment, vision-language models only so far)",
    )
    zero_stage: Literal[1, 2] = Field(
        default=2,
        description="DeepSpeed ZeRO stage: 1 shards the optimizer state, 2 also the gradients (parameters stay whole)",
    )
    num_processes: int = Field(default=1, ge=1, le=MAX_PROCESSES, description="Processes on this node (one per GPU)")
    num_nodes: int = Field(
        default=1, ge=1, le=MAX_PROCESSES, description="Machines taking part; each runs the same step"
    )
    node_rank: int = Field(
        default=0, ge=0, le=MAX_PROCESSES - 1, description="This machine's index (0 reports and saves)"
    )
    master_addr: str = Field(default="127.0.0.1", description="Address of node 0 (multi-node only)")
    master_port: int = Field(
        default=29500, ge=1024, le=65535, description="Rendezvous port on node 0 (multi-node only)"
    )
    distributed_backend: Literal["auto", "nccl", "gloo"] = Field(
        default="auto", description="auto = nccl on GPUs, gloo on CPU"
    )

    @property
    def world_size(self) -> int:
        return self.num_nodes * self.num_processes

    @property
    def is_distributed(self) -> bool:
        return self.distributed_strategy != "none" and self.world_size > 1
