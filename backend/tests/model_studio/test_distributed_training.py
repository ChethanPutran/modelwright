"""DDP / FSDP training on CPU with two gloo processes (the GPU and multi-node paths need hardware to test)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.distributed import DistributedTrainingError
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

from .test_training_programs import _csv, vae_package

TWO_PROCESSES = {"num_processes": 2}


def _regression_csv(path: Path, rows: int = 200) -> Path:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["price"] = x[:, 0] * 3.0 - x[:, 1] * 2.0
    frame.to_csv(path, index=False)
    return path


def _graph_params(tmp_path: Path, strategy: str, **kw: Any) -> GraphTrainingParams:
    from backend.core.engines.model_studio.templates import get_template

    template = get_template("mlp_regressor")
    assert template is not None
    return GraphTrainingParams(
        package=template["package"],
        dataset_path=str(_regression_csv(tmp_path / "d.csv")),
        output_dir=str(tmp_path / "out"),
        learning_rate=3e-3,
        num_epochs=kw.pop("num_epochs", 4),
        device="cpu",
        distributed=DistributedConfig(distributed_strategy=strategy, **TWO_PROCESSES),
        **kw,
    )


def test_ddp_trains_the_graph_and_only_rank_zero_reports(tmp_path: Path) -> None:
    reports: list[str] = []
    result = train_graph(_graph_params(tmp_path, "ddp"), RunHooks(report=lambda p, m, x: reports.append(m)))
    assert result["distributed"]["world_size"] == 2 and result["distributed"]["strategy"] == "ddp"
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert (tmp_path / "out" / "weights.safetensors").exists() and (tmp_path / "out" / "metrics.json").exists()
    assert sum(m == "Training finished" for m in reports) == 1  # one rank reports


def test_ddp_stop_reaches_every_rank_and_resume_finishes(tmp_path: Path) -> None:
    started = time.time()
    checkpoint = tmp_path / "out" / "checkpoint.pt"

    def control() -> str | None:
        # Stop once the first epoch has written its checkpoint (not after a fixed time: spawning the ranks can be slow
        # on a busy runner); the timeout only keeps a broken run from hanging the suite.
        return "stopped" if checkpoint.exists() or time.time() - started > 180 else None

    params = _graph_params(tmp_path, "ddp", num_epochs=2000, max_steps=0)
    stopped = train_graph(params, RunHooks(control=control))
    assert stopped["stopped_early"] and (tmp_path / "out" / "checkpoint.pt").exists()
    resumed = _graph_params(tmp_path, "ddp", num_epochs=stopped["epochs"] + 1, resume_from=str(tmp_path / "out"))
    assert train_graph(resumed)["resumed_from"]


def test_ddp_accumulation_with_ema(tmp_path: Path) -> None:
    result = train_graph(
        _graph_params(tmp_path, "ddp", gradient_accumulation_steps=2, extras=OptimExtras(ema_decay=0.9))
    )
    assert result["steps"] == 4 * 2  # 160 train rows -> 80 per rank -> 3 micro-batches of 32 -> 2 updates per epoch


def test_fsdp_trains_a_program_on_cpu(tmp_path: Path) -> None:
    params = ProgramParams(
        program="vae",
        package=vae_package(),
        dataset_path=str(_csv(tmp_path / "v.csv")),
        output_dir=str(tmp_path / "v"),
        device="cpu",
        num_epochs=3,
        batch_size=32,
        learning_rate=3e-3,
        distributed=DistributedConfig(distributed_strategy="fsdp", **TWO_PROCESSES),
    )
    result = run_program(params)
    assert result["distributed"]["strategy"] == "fsdp" and (tmp_path / "v" / "weights.safetensors").exists()


def test_a_failing_rank_raises_with_its_traceback(tmp_path: Path) -> None:
    params = _graph_params(tmp_path, "ddp")
    params.dataset_path = str(tmp_path / "missing.csv")
    with pytest.raises(DistributedTrainingError, match="rank"):
        train_graph(params)


def test_runner_programs_refuse_distribution(tmp_path: Path) -> None:
    from backend.core.engines.ml.training.programs import ProgramError

    with pytest.raises(ProgramError, match="across processes"):
        run_program(
            ProgramParams(
                program="gan",
                dataset_path="x",
                output_dir="y",
                distributed=DistributedConfig(distributed_strategy="ddp", **TWO_PROCESSES),
            )
        )


def test_fsdp_trains_the_graph_and_restores_the_best_epoch_on_every_rank(tmp_path: Path) -> None:
    # Only rank 0 gets the gathered weights (cpu offload); loading the best epoch back must reach the other ranks.
    result = train_graph(_graph_params(tmp_path, "fsdp", num_epochs=3))
    assert result["distributed"]["strategy"] == "fsdp" and (tmp_path / "out" / "weights.safetensors").exists()
