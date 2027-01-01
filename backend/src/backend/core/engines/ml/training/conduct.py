"""How the generic loop reports, checkpoints and records a run (D29 §5).

The defaults are the loop's own. A program whose saved files, reports or checkpoints have to stay what they were before
it moved onto the loop returns its own from a ``conduct()`` method; ``Conduct`` is the only thing it then overrides.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.loop_parts import MONITORS

if TYPE_CHECKING:
    from backend.core.engines.ml.training.loop_parts import Progress, Scheme, Source
    from backend.core.engines.ml.training.parallel import Parallel
    from backend.core.engines.ml.training.programs import ProgramParams, TrainingProgram


@dataclass
class LoopState:
    """What a checkpoint is written from, or read into."""

    params: ProgramParams
    program: TrainingProgram
    scheme: Scheme
    source: Source
    progress: Progress
    par: Parallel
    hooks: RunHooks
    device: torch.device
    model: torch.nn.Module
    optimizer: Any
    scheduler: Any
    ema: Any
    out_dir: Path
    checkpoint_path: Path
    step: int = 0
    epoch: int = 0  # the last one finished
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunEnd:
    """What the loop knows when a run is over."""

    result: dict[str, Any]  # the loop's own record, without what ``program.save`` returned
    extra: dict[str, Any]  # what ``program.save`` returned
    history: list[dict[str, Any]]
    final: dict[str, float]  # validation of the delivered weights; empty without a validation set
    out_dir: Path
    checkpoint_path: Path
    train_seconds: float = 0.0  # from the first batch to the last, without pauses


@dataclass
class Conduct:
    error: type[ValueError] | None = None  # raised for the loop's refusals (None = ProgramError)
    monitors: tuple[str, ...] = MONITORS  # the first of these in an epoch's record picks the best epoch
    records_stopped_epoch: bool = (
        False  # an epoch cut short is reported and kept in the history (never in a checkpoint)
    )
    keep_checkpoint: bool = False  # the checkpoint stays after the run completes, holding the last epoch
    report_every_steps: int = 0  # reports within an epoch: every this share of its steps (4 = quarters)
    validation_prefix: str = "val_"  # what an epoch's record calls the validation metrics
    record_name: str = "metrics.json"  # the file the run's result is written to, beside the model

    def epochs(self, params: ProgramParams) -> int:
        """How many epochs to run; read after ``setup``, so it may depend on the data."""
        return params.num_epochs

    def evaluate_due(self, epoch: int, stopped: bool) -> bool:
        return True

    def load_final(self, model: torch.nn.Module) -> None:
        """Put other weights than the last ones into the model, before they are validated and saved."""

    def final_weights(self, par: Parallel, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """What ``program.save`` is given. Every process calls it; under FSDP gathering them is collective."""
        return par.weights(model)

    def start_message(self, parameters: int, params: ProgramParams, place: str) -> str:
        return f"Training {parameters:,} parameters ({place})"

    def weight(self, batch: Any) -> int:
        """How much a batch counts in the epoch's training loss."""
        return 1

    def record(self, epoch: int, step: int, means: dict[str, float]) -> dict[str, Any]:
        return {"epoch": epoch, "step": step, **{f"train_{k}": v for k, v in means.items()}}

    def epoch_report(self, record: dict[str, Any], step: int) -> tuple[str, dict[str, Any]]:
        return (
            f"epoch {record['epoch']}, loss {record.get('train_loss', math.nan):.4f}",
            {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()},
        )

    def checkpoint_due(self, epoch: int) -> bool:
        return True

    def checkpoint(
        self, state: dict[str, Any], params: ProgramParams, program: TrainingProgram, scheme: Scheme
    ) -> dict[str, Any]:
        """What is written: the loop's ``state`` plus what says whose it is and the program's own."""
        learnt = scheme.state_dict()
        return {
            "program": params.program,
            **state,
            "program_state": program.state_dict(),
            **({"scheme_state": learnt} if learnt else {}),
        }

    def check(self, checkpoint: dict[str, Any], params: ProgramParams) -> str:
        """Why this checkpoint cannot be resumed from, or ""."""
        if checkpoint.get("program") != params.program:
            return f"The checkpoint is from the {checkpoint.get('program')} program, not {params.program}"
        return ""

    def restore(self, checkpoint: dict[str, Any], program: TrainingProgram, scheme: Scheme) -> None:
        program.load_state_dict(checkpoint.get("program_state") or {})
        scheme.load_state_dict(checkpoint.get("scheme_state") or {})

    def saved(self, checkpoint_path: Path, step: int, hooks: RunHooks) -> None:
        hooks.checkpoint_saved()

    def write(self, at: LoopState) -> None:
        """Save a checkpoint. Every process calls it; the main one writes."""
        weights = at.par.weights(at.model)  # collective under FSDP
        if not at.par.is_main:
            return
        at.out_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "epoch": at.epoch,
            "step": at.step,
            "model": weights,
            "optimizer": at.par.optimizer_state(at.optimizer),
            "scheduler": at.scheduler.state_dict() if at.scheduler else None,
            "ema": at.ema.state_dict() if at.ema else None,
            "history": json.dumps(at.history),
            **(at.progress.state_dict() if at.progress.watching else {}),
            **({"source_state": kept} if (kept := at.source.state_dict()) else {}),
        }
        torch.save(self.checkpoint(state, at.params, at.program, at.scheme), at.checkpoint_path)
        self.saved(at.checkpoint_path, at.step, at.hooks)

    def read(self, at: LoopState, error: type[ValueError]) -> Path:
        """Load the checkpoint ``params.resume_from`` names into the run (its epoch, step and history too)."""
        file = Path(at.params.resume_from)
        file = file / at.checkpoint_path.name if file.is_dir() else file
        if not file.is_file():
            raise error(f"No checkpoint to resume from at {file}")
        checkpoint = torch.load(file, map_location=at.device, weights_only=True)
        if why := self.check(checkpoint, at.params):
            raise error(why)
        at.par.load_weights(at.model, checkpoint["model"])
        if checkpoint.get("optimizer"):
            at.optimizer.load_state_dict(checkpoint["optimizer"])
        if at.scheduler and checkpoint.get("scheduler"):
            at.scheduler.load_state_dict(checkpoint["scheduler"])
        if at.ema and checkpoint.get("ema"):
            at.ema.load_state_dict(checkpoint["ema"])
        self.restore(checkpoint, at.program, at.scheme)
        at.progress.load_state_dict(checkpoint)
        at.source.load_state_dict(checkpoint.get("source_state") or {})
        at.step, at.epoch = int(checkpoint["step"]), int(checkpoint["epoch"])
        at.history = json.loads(checkpoint["history"])
        at.hooks.report(5, f"Resumed from epoch {at.epoch}, step {at.step}", {})
        return file

    def result(self, end: RunEnd) -> dict[str, Any]:
        return {**end.result, **end.extra}

    def done_message(self, params: ProgramParams, stopped: bool) -> str:
        """The last report, which carries the run's metrics; "" = none."""
        return f"{params.program} training finished" + (" (stopped)" if stopped else "")

    def finish(self, par: Parallel) -> None:
        """The end of the run, on every process."""


@runtime_checkable
class HasConduct(Protocol):
    def conduct(self) -> Conduct: ...


__all__ = ["Conduct", "HasConduct", "LoopState", "RunEnd"]
