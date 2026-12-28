"""The shared optimisation options of the training loops: parameter groups, averaged weights, process counts."""

from __future__ import annotations

import pytest
import torch

from backend.core.engines.ml.training.optim import EMA, OptimizerError, build_param_groups, parse_lr_multipliers
from backend.core.engines.ml.training.options import DistributedConfig


def test_param_groups_split_decay_and_learning_rates() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.LayerNorm(4), torch.nn.Linear(4, 1))
    groups = build_param_groups(model, 0.1, 0.01, no_decay_bias_norm=True, lr_multipliers="0.=0.5")
    by = {(g["lr"], g["weight_decay"]): len(g["params"]) for g in groups}
    assert by == {(0.05, 0.01): 1, (0.05, 0.0): 1, (0.1, 0.01): 1, (0.1, 0.0): 3}
    with pytest.raises(OptimizerError, match="match no parameter"):
        build_param_groups(model, 0.1, 0.01, lr_multipliers="nothing=2")
    with pytest.raises(OptimizerError, match="pattern=factor"):
        parse_lr_multipliers("oops")


def test_ema_averages_and_restores() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(model.weight, 1.0)
    ema = EMA(model, 0.5)
    ema.updates = 1000  # past the warm-up
    torch.nn.init.constant_(model.weight, 3.0)
    ema.update(model)
    with ema.applied(model):
        assert float(model.weight) == pytest.approx(2.0)
    assert float(model.weight) == 3.0


def test_distributed_config_world_size() -> None:
    cfg = DistributedConfig(distributed_strategy="ddp", num_processes=2, num_nodes=2)
    assert cfg.world_size == 4 and cfg.is_distributed and not DistributedConfig().is_distributed
