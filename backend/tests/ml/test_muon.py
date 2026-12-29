"""Muon on weight matrices with AdamW on the rest, as one optimizer (ml/training/muon.py)."""

from __future__ import annotations

import copy

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from backend.core.engines.ml.training.config import TrainingConfig
from backend.core.engines.ml.training.muon import MuonAdamW
from backend.core.engines.ml.training.optim import build_optimizer


class _Tagger(nn.Module):
    def __init__(self, tied: bool = False) -> None:
        super().__init__()
        self.embed = nn.Embedding(11, 8)
        self.mix = nn.Conv1d(8, 8, 1)
        self.hidden = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 11, bias=False)
        if tied:
            self.head.weight = self.embed.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.mix(self.embed(tokens).transpose(1, 2)).transpose(1, 2)
        out: torch.Tensor = self.head(self.norm(torch.relu(self.hidden(x))))
        return out


def _optimizer(model: nn.Module, rate: float = 0.01) -> MuonAdamW:
    made = build_optimizer("muon", model, rate, 0.01, no_decay_bias_norm=True, lr_multipliers="head=0.5")
    assert isinstance(made, MuonAdamW)
    return made


def _train(model: nn.Module, optimizer: torch.optim.Optimizer, steps: int) -> float:
    tokens = torch.arange(11).reshape(1, 11)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(tokens)[0], tokens.roll(1)[0])
        loss.backward()
        optimizer.step()
    return float(loss)


def _names(model: nn.Module, part: torch.optim.Optimizer) -> set[str]:
    inside = {id(p) for g in part.param_groups for p in g["params"]}
    return {n for n, p in model.named_parameters() if id(p) in inside}


def test_only_weight_matrices_go_to_muon() -> None:
    model = _Tagger()
    parts = _optimizer(model).parts
    assert _names(model, parts["muon"]) == {"hidden.weight", "head.weight"}
    assert _names(model, parts["adamw"]) == {n for n, _ in model.named_parameters()} - {"hidden.weight", "head.weight"}
    tied = _Tagger(tied=True)
    assert _names(tied, build_optimizer("muon", tied, 0.01, 0.0).parts["muon"]) == {"hidden.weight"}  # type: ignore[attr-defined]


def test_it_learns_and_its_step_is_orthogonal() -> None:
    torch.manual_seed(0)
    model = _Tagger()
    before = model.hidden.weight.detach().clone()
    first = _train(model, build_optimizer("muon", model, 0.01, 0.0), 1)
    step = before - model.hidden.weight.detach()
    sizes = torch.linalg.svdvals(step)
    assert sizes.max() / sizes[: len(sizes) // 2].min() < 4  # the gradient itself has very unequal directions
    assert _train(model, _optimizer(model), 200) < first / 5


def test_a_schedule_reaches_both_parts() -> None:
    model = _Tagger()
    optimizer = _optimizer(model)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.1**step)
    _train(model, optimizer, 1)
    schedule.step()
    rates = {round(g["lr"], 6) for part in optimizer.parts.values() for g in part.param_groups}
    assert rates == {0.001, 0.0005}  # the head has half the rate


def test_a_resumed_run_continues_as_if_it_never_stopped() -> None:
    torch.manual_seed(0)
    model = _Tagger()
    optimizer = _optimizer(model)
    _train(model, optimizer, 3)
    again = copy.deepcopy(model)
    resumed = _optimizer(again)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    schedule = torch.optim.lr_scheduler.LambdaLR(resumed, lambda _: 1.0)  # its groups are still the parts' groups
    assert _train(model, optimizer, 3) == pytest.approx(_train(again, resumed, 3), abs=1e-6)
    assert schedule.optimizer.param_groups[0] is resumed.parts["muon"].param_groups[0]
    with pytest.raises(ValueError, match="optimizer state"):
        resumed.load_state_dict({"adamw": {}})


def test_a_model_without_matrices_uses_adamw_alone() -> None:
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2))
    assert set(build_optimizer("muon", model, 0.01, 0.0).parts) == {"adamw"}  # type: ignore[attr-defined]


def test_strategies_that_split_matrices_are_refused() -> None:
    TrainingConfig(optimizer="muon", distributed_strategy="ddp", num_processes=2)
    with pytest.raises(ValidationError, match="muon needs whole weight matrices"):
        TrainingConfig(optimizer="muon", distributed_strategy="fsdp", num_processes=2)
