"""How the generic loop reports, checkpoints and records a run (D29 §5).

The defaults are the loop's own. A program whose saved files, reports or checkpoints have to stay what they were before
it moved onto the loop returns its own from a ``conduct()`` method; ``Conduct`` is the only thing it then overrides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.loop_parts import MONITORS

if TYPE_CHECKING:
    from backend.core.engines.ml.training.loop_parts import Scheme
    from backend.core.engines.ml.training.programs import ProgramParams, TrainingProgram


@dataclass
class RunEnd:
    """What the loop knows when a run is over."""

    result: dict[str, Any]  # the loop's own record, without what ``program.save`` returned
    extra: dict[str, Any]  # what ``program.save`` returned
    history: list[dict[str, Any]]
    final: dict[str, float]  # validation of the delivered weights; empty without a validation set
    out_dir: Path
    checkpoint_path: Path


@dataclass
class Conduct:
    error: type[ValueError] | None = None  # raised for the loop's refusals (None = ProgramError)
    monitors: tuple[str, ...] = MONITORS  # the first of these in an epoch's record picks the best epoch
    records_stopped_epoch: bool = (
        False  # an epoch cut short is reported and kept in the history (never in a checkpoint)
    )
    keep_checkpoint: bool = False  # the checkpoint stays after the run completes, holding the last epoch
    report_every_steps: int = 0  # reports within an epoch: every this share of its steps (4 = quarters)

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

    def result(self, end: RunEnd) -> dict[str, Any]:
        return {**end.result, **end.extra}

    def done_message(self, params: ProgramParams, stopped: bool) -> str:
        return f"{params.program} training finished" + (" (stopped)" if stopped else "")


@runtime_checkable
class HasConduct(Protocol):
    def conduct(self) -> Conduct: ...


__all__ = ["Conduct", "HasConduct", "RunEnd"]
