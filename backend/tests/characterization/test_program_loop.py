"""The generic loop over ``TrainingProgram``: the loop that the other trainers move onto."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.engines.ml.training.options import OptimExtras
from backend.core.engines.ml.training.programs import (
    CHECKPOINT_FILE,
    ProgramContext,
    ProgramParams,
    ProgramSetup,
    train_with_loop,
)

from .golden import Recorder, check, check_weights, files, old_checkpoint


class Regression:
    """A small network with dropout, and a state of its own (how many steps it has seen)."""

    def __init__(self) -> None:
        self.seen = 0

    def setup(self, ctx: ProgramContext) -> ProgramSetup:
        generator = torch.Generator().manual_seed(7)
        x = torch.randn(96, 4, generator=generator)
        y = x @ torch.tensor([1.0, -2.0, 0.5, 0.0]) + 0.1
        model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.1), nn.Linear(8, 1))
        return ProgramSetup(
            model,
            torch.utils.data.TensorDataset(x[:80], y[:80]),
            torch.utils.data.TensorDataset(x[80:], y[80:]),
        )

    def step(self, model: nn.Module, batch: Any, ctx: ProgramContext) -> tuple[torch.Tensor, dict[str, float]]:
        x, y = batch
        error = model(x.to(ctx.device)).squeeze(1) - y.to(ctx.device)
        self.seen += 1
        return error.pow(2).mean(), {"mae": float(error.abs().mean())}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: ProgramContext) -> dict[str, float]:
        x, y = val_set.tensors
        return {"mse": float((model(x.to(ctx.device)).squeeze(1) - y.to(ctx.device)).pow(2).mean())}

    def state_dict(self) -> dict[str, Any]:
        return {"seen": self.seen}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seen = int(state.get("seen", 0))

    def save(
        self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: ProgramContext
    ) -> dict[str, Any]:
        torch.save(weights, out_dir / "weights.pt")
        return {"steps_seen": self.seen}


def _params(out: Path, resume_from: Path | None = None) -> ProgramParams:
    return ProgramParams(
        program="records",  # any registered name: the loop only records it
        dataset_path="",
        output_dir=str(out),
        learning_rate=1e-2,
        weight_decay=0.01,
        batch_size=8,
        num_epochs=4,
        scheduler="cosine",
        gradient_accumulation_steps=2,
        device="cpu",
        resume_from=str(resume_from or ""),
        extras=OptimExtras(ema_decay=0.9),
    )


def _run(out: Path, root: Path, resume_from: Path | None = None, stop_after_epoch: int = 0) -> dict[str, Any]:
    recorder = Recorder((lambda m: m.get("epoch") == stop_after_epoch) if stop_after_epoch else None)
    result = train_with_loop(Regression(), _params(out, resume_from), recorder.hooks)
    return {"result": result, "reported": recorder.metrics, "files": files(out), "checkpoints": recorder.checkpoints}


def _weights(folder: Path) -> dict[str, torch.Tensor]:
    return torch.load(folder / "weights.pt", weights_only=True)


def test_a_complete_run(tmp_path: Path) -> None:
    check("program_full", _run(tmp_path / "out", tmp_path), tmp_path)
    check_weights("program_full", _weights(tmp_path / "out"))


def test_stop_then_resume(tmp_path: Path) -> None:
    check("program_stopped", _run(tmp_path / "first", tmp_path, stop_after_epoch=2), tmp_path)
    saved = torch.load(tmp_path / "first" / CHECKPOINT_FILE, weights_only=True)
    check("program_checkpoint", {"keys": sorted(saved), "epoch": saved["epoch"], "step": saved["step"]}, tmp_path)
    check("program_resumed", _run(tmp_path / "second", tmp_path, resume_from=tmp_path / "first"), tmp_path)
    check_weights("program_resumed", _weights(tmp_path / "second"))


def test_a_checkpoint_of_the_old_code_resumes(tmp_path: Path) -> None:
    if not (tmp_path / "first").exists():
        _run(tmp_path / "first", tmp_path, stop_after_epoch=2)
    old = old_checkpoint("program_old_checkpoint", tmp_path / "first" / CHECKPOINT_FILE, tmp_path / "old")
    check("program_resumed_old", _run(tmp_path / "out", tmp_path, resume_from=old), tmp_path)
    check_weights("program_resumed_old", _weights(tmp_path / "out"))
