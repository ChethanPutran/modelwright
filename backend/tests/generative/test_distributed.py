"""Training programs of the plugin on two processes (CPU, gloo)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pytest

from backend.core.engines.ml.training.options import DistributedConfig
from backend.core.engines.ml.training.programs import ProgramParams, run_program

from .test_training_programs import _csv, vae_package

TWO_PROCESSES = {"num_processes": 2}


def _installed() -> bool:
    try:
        return bool(distribution("modelwright-generative"))
    except PackageNotFoundError:
        return False


@pytest.mark.skipif(not _installed(), reason="the other processes load the installed plugin")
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


@pytest.mark.skipif(not _installed(), reason="the other processes load the installed plugin")
def test_deepspeed_trains_a_program_with_accumulation(tmp_path: Path) -> None:
    pytest.importorskip("deepspeed")
    params = ProgramParams(
        program="vae",
        package=vae_package(),
        dataset_path=str(_csv(tmp_path / "v.csv")),
        output_dir=str(tmp_path / "v"),
        device="cpu",
        num_epochs=3,
        batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=3e-3,
        distributed=DistributedConfig(distributed_strategy="deepspeed", **TWO_PROCESSES),
    )
    result = run_program(params)
    assert result["distributed"]["strategy"] == "deepspeed" and (tmp_path / "v" / "weights.safetensors").exists()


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
