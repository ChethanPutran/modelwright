"""What a training loop does differently on several processes, in one place for every trainer that writes its own loop.

A loop builds a ``Parallel`` and calls it at the same points whatever the strategy, and in a single process too, where
every call does the plain thing. The order is: ``sampler`` for the training set, ``wrap`` the model, then build the
optimizer over its parameters (FSDP shards in place), ``accumulating`` around each micro-batch, ``step`` at the end
of a window. Starting the processes is ``start``; the strategies themselves are in ``distributed``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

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
        return distributed.wrap_model(model, self.ctx) if self.ctx else model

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
    ) -> None:
        """Apply the accumulated gradients: clip, step the optimizer and the schedule, clear the gradients."""
        if grad_clip > 0:
            amp.unscale(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        amp.step(optimizer)
        optimizer.zero_grad()
        if scheduler:
            scheduler.step()

    def weights(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """A whole copy of the weights. Every process must call it; under FSDP only the main one gets them."""
        return distributed.full_state_dict(model, self.ctx)

    def load_weights(self, model: nn.Module, state: dict[str, torch.Tensor]) -> None:
        """Put whole weights back into the model; every process must call it."""
        distributed.load_full_state_dict(model, state, self.ctx)

    def optimizer_state(self, optimizer: Any) -> Any:
        """The optimizer's state for a checkpoint; None under FSDP, where each process holds only its shard."""
        return None if self.fsdp else optimizer.state_dict()

    def summary(self) -> dict[str, Any] | None:
        """What the run record keeps about the distribution; None in a single process."""
        return distributed.summary(self.cfg) if self.ctx else None
