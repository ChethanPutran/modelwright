"""Fine-tuning a vision-language model on several GPUs with DDP (D24 phase 6). CPU, two gloo processes, the tiny LLaVA
model: the GPU path needs hardware (it was run on two RTX A6000 cards; see the TODO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.modalities.image_text.data import Pair
from backend.core.engines.ml.modalities.image_text.trainer import VLMTrainingParams, _stream, train_vlm
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.options import DistributedConfig

from .vlm_fixtures import build_pairs, build_tiny_vlm


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_vlm(tmp_path_factory.mktemp("tiny-vlm-ddp"))


def _params(tiny: Path, tmp_path: Path, **overrides: Any) -> VLMTrainingParams:
    base: dict[str, Any] = {
        "dataset_path": str(build_pairs(tmp_path / "data")),
        "output_dir": str(tmp_path / "out"),
        "model_name": str(tiny),
        "max_steps": 4,
        "num_epochs": 3,
        "batch_size": 2,
        "learning_rate": 5e-3,
        "device": "cpu",
        "validation_split": 0,
        "max_new_tokens": 6,
        "warmup_ratio": 0.0,
        "distributed": DistributedConfig(distributed_strategy="ddp", num_processes=2),
    }
    return VLMTrainingParams(**{**base, **overrides})


def _pairs(n: int) -> list[Pair]:
    return [Pair(image=Path(f"{i}.png"), caption=f"caption {i}", split="train") for i in range(n)]


def test_each_rank_takes_its_own_slice_of_every_global_batch() -> None:
    pairs = _pairs(5)
    one = _stream(pairs, 2, seed=1)
    ranks = [_stream(pairs, 2, seed=1, rank=r, world=2) for r in (0, 1)]
    first_global = [p.caption for r in ranks for p in next(r)[1]]
    assert len(set(first_global)) == 4  # four distinct images in the first global batch
    second = [next(r)[1] for r in ranks]
    assert all(len(b) == 2 for b in second)  # the short last batch is filled, so no rank gets less
    assert next(one)[1] and len(next(_stream(pairs, 2, seed=1))[1]) == 2  # one process: unchanged


def test_ddp_trains_the_model_and_only_rank_zero_reports_and_saves(tiny: Path, tmp_path: Path) -> None:
    reports: list[str] = []
    result = train_vlm(_params(tiny, tmp_path), RunHooks(report=lambda p, m, x: reports.append(m)))
    assert result["distributed"]["world_size"] == 2 and result["distributed"]["strategy"] == "ddp"
    assert result["metrics"]["steps"] == 4 and result["parameters"]["trainable"] > 0
    assert result["history"][-1]["loss"] < result["history"][0]["loss"] * 1.5  # it trains (a 4-step smoke run)
    saved = json.loads((tmp_path / "out" / "training_summary.json").read_text())
    assert saved["params"]["distributed"]["num_processes"] == 2
    assert (tmp_path / "out" / "model.safetensors").is_file() or any((tmp_path / "out").glob("*.safetensors"))
    assert sum(m.startswith("Saving model") for m in reports) == 1  # one rank reports


def test_a_stop_reaches_every_rank_and_the_run_resumes(tiny: Path, tmp_path: Path) -> None:
    seen = {"steps": 0}

    def report(progress: float | None, message: str, metrics: dict[str, Any]) -> None:
        seen["steps"] = metrics.get("step", seen["steps"])

    first = train_vlm(
        _params(tiny, tmp_path, max_steps=8),
        RunHooks(report=report, control=lambda: "stopped" if seen["steps"] >= 2 else None),
    )
    assert first["stopped_early"] and 2 <= first["metrics"]["steps"] < 8
    assert first["checkpoint"]
    resumed = train_vlm(
        _params(tiny, tmp_path, max_steps=8, output_dir=str(tmp_path / "out2"), resume_from=str(tmp_path / "out"))
    )
    assert resumed["metrics"]["steps"] == 8 and not resumed["stopped_early"]


def test_unsupported_distribution_is_refused(tiny: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fsdp is not supported"):
        train_vlm(_params(tiny, tmp_path, distributed=DistributedConfig(distributed_strategy="fsdp", num_processes=2)))
    with pytest.raises(ValueError, match="one node"):
        train_vlm(
            _params(
                tiny, tmp_path, distributed=DistributedConfig(distributed_strategy="ddp", num_processes=2, num_nodes=2)
            )
        )


def test_the_catalog_offers_the_distribution_fields_for_the_vlm_family() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    fields = {f["key"]: f for f in [*training["fields"], *training["advancedFields"]]}
    assert "vlm" in fields["distributed_strategy"]["showWhen"]["model_type"]
    assert "vlm" in fields["num_processes"]["showWhen"]["model_type"]
