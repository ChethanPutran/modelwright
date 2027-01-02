"""The parts the generic training loop takes besides a program (D29 §5): where batches come from, how the model learns
from one, and when training has learnt enough.

A program that wants another source or scheme than the defaults has a ``data_source(setup, ctx)`` or ``learning_scheme(ctx)`` method;
every program written without them trains as before.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from torch import nn

from backend.core.engines.ml.training.targets import target_met

if TYPE_CHECKING:
    from backend.core.engines.ml.training.optim import Amp
    from backend.core.engines.ml.training.parallel import Parallel
    from backend.core.engines.ml.training.programs import ProgramContext, ProgramParams, ProgramSetup, TrainingProgram

FOLD = 1000  # batch losses kept before they are summed
MONITORS = ("val_loss", "train_loss")  # the first of these in an epoch's record says whether it was the best


# --------------------------------------------------------------------------- where batches come from


class Source(Protocol):
    """The batches of one epoch. It may look at the model (an environment acting with it); a dataset does not."""

    def __len__(self) -> int: ...  # batches an epoch

    def set_epoch(self, epoch: int) -> None: ...

    def batches(self, model: nn.Module) -> Iterator[Any]: ...

    def state_dict(self) -> dict[str, Any]: ...  # empty, or what a resume needs to continue at the same place

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class DatasetSource:
    """The default: a torch dataset, shuffled by the seed, each process of a distributed run reading its own part."""

    def __init__(
        self, dataset: Any, batch_size: int, seed: int, sampler: Any = None, drop_last: bool = False, collate: Any = None
    ) -> None:
        self.sampler = sampler
        self.loader: torch.utils.data.DataLoader[Any] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            drop_last=drop_last,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(seed),
        )

    def __len__(self) -> int:
        return len(self.loader)

    def set_epoch(self, epoch: int) -> None:
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)

    def batches(self, model: nn.Module) -> Iterator[Any]:
        return iter(self.loader)

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None


# --------------------------------------------------------------------------- how the model learns


@dataclass
class Turn:
    """One micro-batch, and what an update is made with."""

    program: TrainingProgram
    model: nn.Module  # what the forward pass goes through (the DDP wrapper, the DeepSpeed engine)
    batch: Any
    ctx: ProgramContext
    window: int  # micro-batches in this update, and
    boundary: bool  # whether this is its last one
    amp: Amp
    optimizer: torch.optim.Optimizer
    scheduler: Any
    par: Parallel
    parameters: Callable[[], Iterator[nn.Parameter]]  # the model's own, for clipping


class Scheme:
    """One loss, one optimizer, one step: the default. Distillation, say, adds a teacher's part to the loss; a GAN
    takes over the whole update."""

    def prepare(self, model: nn.Module, ctx: ProgramContext) -> nn.Module:
        """The module the optimizer trains: the model, or the model with layers that only help it learn."""
        return model

    def loss(
        self, program: TrainingProgram, model: nn.Module, batch: Any, ctx: ProgramContext
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return program.step(model, batch, ctx)

    def update(self, turn: Turn) -> tuple[torch.Tensor, dict[str, Any]]:
        """Learn from one micro-batch: gradients, and at the end of a window the optimizer's step. Returns the loss
        and the metrics of the batch (numbers, or tensors left on the device)."""
        with turn.par.accumulating(turn.model, turn.boundary):
            with turn.amp.autocast():
                loss, metrics = self.loss(turn.program, turn.model, turn.batch, turn.ctx)
            turn.par.backward(turn.amp, loss, turn.window)
        if turn.boundary:
            turn.par.step(turn.amp, turn.optimizer, turn.scheduler, turn.parameters(), self.grad_clip)
        return loss, metrics

    grad_clip = 0.0  # set by the loop from the run's setting
    # Micro-batches in one optimizer step, for a scheme that takes a whole window from its source as one batch; 0 =
    # the run's ``gradient_accumulation_steps``.
    accumulation = 0

    def optimizer(self, model: nn.Module, params: ProgramParams) -> torch.optim.Optimizer | None:
        """An optimizer of the scheme's own over ``model``; None = the run's ``optimizer`` setting."""
        return None

    def after_step(self, model: nn.Module) -> None:
        """Called after every optimizer update."""

    def schedule(self, optimizer: torch.optim.Optimizer, total_steps: int) -> Any:
        """A learning-rate schedule of the scheme's own; None = the run's ``scheduler`` setting."""
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None


@runtime_checkable
class HasSource(Protocol):
    def data_source(self, setup: ProgramSetup, ctx: ProgramContext) -> Source: ...


@runtime_checkable
class HasScheme(Protocol):
    def learning_scheme(self, ctx: ProgramContext) -> Scheme: ...


# --------------------------------------------------------------------------- the losses of an epoch


class Losses:
    """The batches' losses, left on the device until they are needed (reading one back makes the GPU wait), and folded
    into a sum every ``FOLD`` batches: an epoch of a streamed source has no bound on how many there are."""

    def __init__(self) -> None:
        self._losses: list[torch.Tensor] = []
        self._weights: list[int] = []
        self._sums: list[float] = []  # of the batches already folded away
        self._folded = 0
        self._finite = True
        self.weight = 0

    def add(self, loss: torch.Tensor, weight: int = 1) -> None:
        self._losses.append(loss.detach())
        self._weights.append(weight)
        self.weight += weight
        if len(self._losses) == FOLD:
            self._fold()

    def _fold(self) -> None:
        values = torch.stack(self._losses).tolist()
        self._sums.append(math.fsum(v * w for v, w in zip(values, self._weights, strict=True)))
        self._finite = self._finite and all(math.isfinite(v) for v in values)
        self._folded += len(values)
        self._losses, self._weights = [], []

    def __len__(self) -> int:
        return self._folded + len(self._losses)

    def mean(self) -> float:
        """Their weighted mean (0 without any); NaN or infinity when any of them was."""
        if not len(self):
            return 0.0
        values = torch.stack(self._losses).tolist() if self._losses else []
        rest = (v * w for v, w in zip(values, self._weights, strict=True))
        return math.fsum([*self._sums, *rest]) / self.weight

    def finite(self) -> bool:
        return self._finite and (not self._losses or bool(torch.isfinite(torch.stack(self._losses)).all()))


# --------------------------------------------------------------------------- when it has learnt enough


class Progress:
    """The best epoch so far, and whether training should stop: a target reached, or no better epoch for ``patience``."""

    def __init__(
        self,
        patience: int = 0,
        target_metric: str = "",
        target_op: str = "<=",
        target_value: float = 0.0,
        keep_best: bool = False, monitors: tuple[str, ...] = MONITORS,
    ) -> None:
        self.patience, self.keep_best, self.monitors = patience, keep_best, monitors
        self.target_metric, self.target_op, self.target_value = target_metric, target_op, target_value
        self.best_loss, self.best_epoch, self.since_best = math.inf, 0, 0
        self.best_state: dict[str, torch.Tensor] | None = None
        self.target_hit = self.early_stopped = False

    @property
    def watching(self) -> bool:
        """Whether anything here is asked for; when not, checkpoints and results are as without it."""
        return bool(self.patience or self.target_metric or self.keep_best)

    def observe(self, record: dict[str, Any]) -> bool:
        """Note an epoch's record; True when it is the best so far. One without any monitor (not evaluated) does not
        count against the patience."""
        loss = next((record[name] for name in self.monitors if name in record), None)
        if loss is None:
            return False
        if loss < self.best_loss:
            self.best_loss, self.since_best = loss, 0
            self.best_epoch = record.get("epoch", record.get("step", 0))
            return True
        self.since_best += 1
        return False

    def stop_message(self, record: dict[str, Any]) -> str:
        """Why training should stop after this epoch, or "" to go on."""
        if self.target_metric and target_met(record, self.target_metric, self.target_op, self.target_value):
            self.target_hit = True
            return f"Target met: {self.target_metric} {self.target_op} {self.target_value}"
        if self.patience and self.since_best >= self.patience:
            self.early_stopped = True
            return f"Early stopping: no validation improvement for {self.since_best} epochs"
        return ""

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "best_state": self.best_state,
            "since_best": self.since_best,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best_loss = float(state.get("best_loss", math.inf))
        self.best_epoch = int(state.get("best_epoch", 0))
        self.best_state = state.get("best_state")
        self.since_best = int(state.get("since_best", 0))
