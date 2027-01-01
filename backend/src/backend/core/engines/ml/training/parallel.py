"""What a training loop does differently on several processes, in one place for every trainer that writes its own loop.

A loop builds a ``Parallel`` and calls it at the same points whatever the strategy, and in a single process too, where
every call does the plain thing. The order is: ``sampler`` for the training set, ``wrap`` the model, build the
optimizer over its parameters (FSDP shards in place), ``attach`` them (DeepSpeed takes them over); then per
micro-batch ``backward`` inside ``accumulating``, and ``step`` at the end of a window. Starting the processes is
``start``; the strategies themselves are in ``distributed``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, cast

import torch
from torch import nn

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training import distributed
from backend.core.engines.ml.training.options import DistributedConfig


def start(
    target: Callable[..., dict[str, Any]], params: Any, cfg: DistributedConfig, hooks: RunHooks
) -> dict[str, Any]:
    """Run ``target(params, hooks)``: in this process, or in the processes ``cfg`` asks for. ``target`` must be a
    module-level function."""
    if distributed.current() is None and cfg.is_distributed:
        return distributed.launch(target, params, cfg, hooks)
    return target(params, hooks)


class Parallel:
    """This process's share of a training run."""

    def __init__(self, cfg: DistributedConfig) -> None:
        self.cfg = cfg
        self.ctx = distributed.current()
        self.engine: Any = None  # DeepSpeed's, once attached
        if self.deepspeed:
            distributed.require_deepspeed()

    @property
    def rank(self) -> int:
        return self.ctx.rank if self.ctx else 0

    @property
    def world_size(self) -> int:
        return self.ctx.world_size if self.ctx else 1

    @property
    def is_main(self) -> bool:
        """Whether this process reports and writes the files."""
        return self.rank == 0

    @property
    def fsdp(self) -> bool:
        """Parameters and optimizer state are split over the processes, so gathering them takes every process."""
        return self.ctx is not None and self.ctx.strategy == "fsdp"

    @property
    def deepspeed(self) -> bool:
        return self.ctx is not None and self.ctx.strategy == "deepspeed"

    def refusal(self, mixed_precision: str) -> str | None:
        """Why this run cannot be spread with its strategy; None when it can."""
        if self.deepspeed and mixed_precision == "fp16":
            return "DeepSpeed runs here use bf16 or fp32; fp16 needs DeepSpeed's own loss scaling (not built)"
        return None

    def device(self, requested: str) -> torch.device:
        """The process's GPU or the CPU; ``requested`` is the step's device setting, for a single process."""
        if self.ctx:
            return self.ctx.device
        return torch.device("cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu")

    def sampler(self, dataset: Any, seed: int) -> Any:
        """This process's part of the training set; None in a single process (the loader shuffles itself)."""
        return distributed.distributed_sampler(dataset, self.ctx, seed) if self.ctx else None

    def wrap(self, model: nn.Module) -> nn.Module:
        """The module to run the forward pass through. Build the optimizer after this."""
        if self.ctx is None or self.deepspeed:  # DeepSpeed wraps later, in ``attach``
            return model
        return distributed.wrap_model(model, self.ctx)

    def batches(self, loader_length: int, accumulation: int) -> int:
        """How many micro-batches of an epoch to use. DeepSpeed steps after every ``accumulation`` of them, so a
        short last window is left out."""
        if not self.deepspeed:
            return max(1, loader_length)
        if loader_length < accumulation:
            raise ValueError(
                f"DeepSpeed needs at least {accumulation} batches per process and epoch (the gradient accumulation); "
                f"there are {loader_length}. Lower the accumulation or the batch size."
            )
        return loader_length - loader_length % accumulation

    def attach(
        self,
        model: nn.Module,
        forward_model: nn.Module,
        optimizer: Any,
        scheduler: Any,
        micro_batch: int,
        accumulation: int,
        grad_clip: float,
    ) -> nn.Module:
        """The module to run the forward pass through once the optimizer exists."""
        if not self.deepspeed:
            return forward_model
        model.float()  # one type for ZeRO's flat buffers; bf16 is applied by autocast
        trainable = [p for group in optimizer.param_groups for p in group["params"]]
        self.engine, _, _ = distributed.deepspeed_engine(
            model, trainable, optimizer, scheduler, self.cfg.zero_stage, micro_batch, accumulation, grad_clip
        )
        return cast("nn.Module", self.engine)

    def backward(self, amp: Any, loss: Any, window: int) -> None:
        """Gradients of one micro-batch's loss, as its share of a window of ``window`` micro-batches."""
        if self.engine is not None:  # divides by the accumulation itself, and steps at the end of a window
            self.engine.backward(loss)
            self.engine.step()
        else:
            amp.backward(loss / window)

    def accumulating(self, forward_model: nn.Module, sync: bool) -> AbstractContextManager[None]:
        """Around one micro-batch: gradients are exchanged only when ``sync``, at the end of a window."""
        return distributed.accumulating(forward_model, self.ctx, sync)

    def step(
        self,
        amp: Any,
        optimizer: Any,
        scheduler: Any,
        parameters: Any,
        grad_clip: float,
    ) -> torch.Tensor | None:
        """Apply the accumulated gradients: clip, step the optimizer and the schedule, clear the gradients. With
        DeepSpeed the engine has done all of it in ``backward``. Returns the gradients' norm before clipping, when it
        clipped them."""
        if self.engine is not None:
            return None
        norm = None
        if grad_clip > 0:
            amp.unscale(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        amp.step(optimizer)
        optimizer.zero_grad()
        if scheduler:
            scheduler.step()
        return norm

    def weights(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """A whole copy of the weights. Every process must call it; under FSDP only the main one gets them."""
        return distributed.full_state_dict(model, self.ctx)

    def load_weights(self, model: nn.Module, state: dict[str, torch.Tensor]) -> None:
        """Put whole weights back into the model; every process must call it."""
        distributed.load_full_state_dict(model, state, self.ctx)

    def optimizer_state(self, optimizer: Any) -> Any:
        """The optimizer's state for a checkpoint; None under FSDP and DeepSpeed, where each process holds only its
        shard, so a resume starts the optimizer's moments again."""
        return None if self.fsdp or self.deepspeed else optimizer.state_dict()

    def summary(self) -> dict[str, Any] | None:
        """What the run record keeps about the distribution; None in a single process."""
        return distributed.summary(self.cfg) if self.ctx else None
