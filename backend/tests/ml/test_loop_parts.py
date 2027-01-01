"""What the generic loop takes besides a program (D29 §5): a source, a scheme, early stopping and the best weights."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.loop_parts import Losses, Progress, Scheme
from backend.core.engines.ml.training.programs import ProgramError, ProgramParams, ProgramSetup, train_with_loop


class Line:
    """y = 2x, learnt by one weight. Validation gets worse after every epoch unless ``improves``."""

    def __init__(self, improves: bool = True) -> None:
        self.improves = improves
        self.evaluations = 0

    def setup(self, ctx: Any) -> ProgramSetup:
        x = torch.linspace(-1, 1, 16).unsqueeze(1)
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        return ProgramSetup(model, torch.utils.data.TensorDataset(x, 2 * x), val_set=(x, 2 * x))

    def step(self, model: nn.Module, batch: Any, ctx: Any) -> tuple[torch.Tensor, dict[str, float]]:
        x, y = batch
        return (model(x) - y).pow(2).mean(), {}

    def evaluate(self, model: nn.Module, val_set: Any, ctx: Any) -> dict[str, float]:
        self.evaluations += 1
        x, y = val_set
        return {"loss": float((model(x) - y).pow(2).mean()) if self.improves else float(self.evaluations)}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def save(self, out_dir: Path, model: nn.Module, weights: dict[str, torch.Tensor], ctx: Any) -> dict[str, Any]:
        save_file(weights, str(out_dir / "weights.safetensors"))
        return {}


def _run(program: Any, out: Path, hooks: RunHooks | None = None, **settings: Any) -> dict[str, Any]:
    params = ProgramParams(
        program="line",
        dataset_path="",
        output_dir=str(out),
        device="cpu",
        batch_size=4,
        learning_rate=0.05,
        optimizer="sgd",
        **settings,
    )
    return train_with_loop(program, params, hooks or RunHooks())


def _weight(result: dict[str, Any]) -> float:
    return float(load_file(str(Path(result["model_path"]) / "weights.safetensors"))["weight"])


def test_early_stopping_keeps_the_best_epochs_weights(tmp_path: Path) -> None:
    result = _run(Line(improves=False), tmp_path / "out", num_epochs=10, early_stopping_patience=2, keep_best=True)
    assert (result["epochs"], result["best_epoch"], result["stop_reason"]) == (3, 1, "early_stopping")
    one = _run(Line(), tmp_path / "one", num_epochs=1)
    assert _weight(result) == pytest.approx(_weight(one))
    assert "stop_reason" not in one and "best_epoch" not in one  # nothing asked for, nothing added


def test_a_target_ends_the_run(tmp_path: Path) -> None:
    result = _run(Line(), tmp_path / "out", num_epochs=50, target_metric="val_loss", target_value=0.5)
    assert result["target_met"] and result["stop_reason"] == "target_met" and result["epochs"] < 50
    assert result["history"][-1]["val_loss"] <= 0.5 < result["history"][0]["val_loss"]


def test_the_best_epoch_survives_a_stop_and_resume(tmp_path: Path) -> None:
    calls = {"n": 0}

    def control() -> str:
        calls["n"] += 1
        return "stopped" if calls["n"] > 6 else "running"

    settings = {"num_epochs": 6, "early_stopping_patience": 3, "keep_best": True}
    stopped = _run(Line(improves=False), tmp_path / "out", RunHooks(control=control), **settings)
    assert stopped["stop_reason"] == "stopped"
    resumed = _run(Line(improves=False), tmp_path / "out", resume_from=stopped["checkpoint"], **settings)
    assert resumed["best_epoch"] == 1 and resumed["stop_reason"] == "early_stopping"


class Halves:
    """A source of its own: two batches an epoch, whatever the train set holds."""

    def __init__(self) -> None:
        self.epochs: list[int] = []

    def __len__(self) -> int:
        return 2

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)

    def batches(self, model: nn.Module) -> Iterator[Any]:
        x = torch.ones(4, 1)
        return iter([(x, 2 * x), (-x, -2 * x)])

    def state_dict(self) -> dict[str, Any]:
        return {"seen": len(self.epochs)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epochs = [0] * state.get("seen", 0)


class Counting(Scheme):
    steps = 0

    def after_step(self, model: nn.Module) -> None:
        self.steps += 1


def test_a_program_brings_its_own_source_and_scheme(tmp_path: Path) -> None:
    source, scheme = Halves(), Counting()

    class Own(Line):
        def data_source(self, setup: Any, ctx: Any) -> Halves:
            return source

        def learning_scheme(self, ctx: Any) -> Scheme:
            return scheme

    result = _run(Own(), tmp_path / "out", num_epochs=3)
    assert (result["steps"], scheme.steps, source.epochs) == (6, 6, [1, 2, 3])


def test_a_loss_that_is_no_number_ends_the_run_before_it_is_saved(tmp_path: Path) -> None:
    class Broken(Line):
        def step(self, model: nn.Module, batch: Any, ctx: Any) -> tuple[torch.Tensor, dict[str, float]]:
            loss, metrics = super().step(model, batch, ctx)
            return loss * math.nan, metrics

    with pytest.raises(ProgramError, match="finite number by step"):
        _run(Broken(), tmp_path / "out", num_epochs=2)
    assert not (tmp_path / "out" / "checkpoint.pt").exists()


def test_losses_are_summed_when_asked() -> None:
    losses = Losses()
    assert losses.mean() == 0.0 and losses.finite()
    for value, weight in ((1.0, 3), (3.0, 1)):
        losses.add(torch.tensor(value), weight)
    assert losses.mean() == 1.5 and len(losses) == 2
    assert Progress().watching is False
