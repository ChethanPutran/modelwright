"""The launcher of multi-process training: a process that is gone ends the run instead of leaving the others waiting."""

import os
import time
from typing import Any

import pytest
import torch
import torch.distributed as dist

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training import distributed
from backend.core.engines.ml.training.distributed import DistributedTrainingError, launch
from backend.core.engines.ml.training.options import DistributedConfig

CONFIG = DistributedConfig(distributed_strategy="ddp", num_processes=2, distributed_backend="gloo")


def _rank_one_is_killed(params: Any, hooks: RunHooks) -> dict[str, Any]:
    ctx = distributed.current()
    assert ctx is not None
    if ctx.rank == 1:
        os._exit(9)
    time.sleep(120)  # what a collective does while a peer is missing
    return {}


def _all_finish(params: Any, hooks: RunHooks) -> dict[str, Any]:
    dist.barrier()
    return {"value": params}


def test_a_killed_process_ends_the_run() -> None:
    started = time.monotonic()
    with pytest.raises(DistributedTrainingError, match=r"rank 1 ended without a message \(exit code 9\)"):
        launch(_rank_one_is_killed, None, CONFIG, RunHooks())
    assert time.monotonic() - started < 100


def test_processes_that_finish_return_the_result() -> None:
    assert launch(_all_finish, 7, CONFIG, RunHooks()) == {"value": 7}


def test_more_processes_than_gpus_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    cfg = DistributedConfig(distributed_strategy="ddp", num_processes=2)
    with pytest.raises(DistributedTrainingError, match=r"2 training processes need 2 GPUs.*this run has 1"):
        launch(_all_finish, None, cfg, RunHooks())


def test_a_strategy_without_a_wrapper_is_refused() -> None:
    """The bare model would train apart on every rank (ISS-0720)."""
    ctx = distributed.DistContext(0, 0, 2, "deepspeed", torch.device("cpu"))
    with pytest.raises(DistributedTrainingError, match="'deepspeed'"):
        distributed.wrap_model(torch.nn.Linear(1, 1), ctx)
