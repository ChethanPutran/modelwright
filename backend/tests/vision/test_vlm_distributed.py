"""Fine-tuning a vision-language model on several GPUs with DDP (D24 phase 6). CPU, two gloo processes, the tiny LLaVA
model: the GPU path needs hardware (it was run on two RTX A6000 cards; see the TODO)."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from first_party_plugins import registered, use
from ml.vlm_fixtures import build_pairs, build_tiny_vlm

from backend.core.engines.ml.modalities.image_text.data import Pair
from backend.core.engines.ml.modalities.image_text.vlm import VLMTrainingParams
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.options import DistributedConfig

use("modelwright-vision")
from modelwright_vision.trainer import _stream, train_vlm


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-vision"):
        yield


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


def test_two_nodes_train_one_model_together(tiny: Path, tmp_path: Path) -> None:
    """Two single-process "nodes" on one host, as the same step started on two machines: node 0 rendezvouses, both
    train the same steps, node 0 reports and writes the model, node 1 reports nothing."""
    import socket
    from concurrent.futures import ThreadPoolExecutor

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def node(rank: int) -> dict[str, Any]:
        distributed = DistributedConfig(
            distributed_strategy="ddp",
            num_processes=1,
            num_nodes=2,
            node_rank=rank,
            master_addr="127.0.0.1",
            master_port=port,
            distributed_backend="gloo",
        )
        return train_vlm(_params(tiny, tmp_path, distributed=distributed), RunHooks(report=lambda p, m, x: None))

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(node, (0, 1))
    assert first["distributed"]["world_size"] == 2 and first["distributed"]["num_nodes"] == 2
    assert first["metrics"]["steps"] == 4 and second == {"reported_by_node_0": True}
    assert any((tmp_path / "out").glob("*.safetensors"))


def test_fsdp_trains_a_sharded_model_and_saves_the_whole_one(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText

    reports: list[str] = []
    fsdp = DistributedConfig(distributed_strategy="fsdp", num_processes=2, distributed_backend="gloo")
    result = train_vlm(
        _params(tiny, tmp_path, distributed=fsdp, gradient_accumulation_steps=2),
        RunHooks(report=lambda p, m, x: reports.append(m)),
    )
    assert result["distributed"]["strategy"] == "fsdp" and result["distributed"]["world_size"] == 2
    assert result["metrics"]["steps"] == 4 and result["parameters"]["trainable"] > 0
    assert result["history"][-1]["loss"] < result["history"][0]["loss"] * 1.5
    assert sum(m.startswith("Saving model") for m in reports) == 1
    # the saved folder is a whole model that loads and differs from the pretrained one where LoRA and the projector train
    before = AutoModelForImageTextToText.from_pretrained(str(tiny)).state_dict()
    after = AutoModelForImageTextToText.from_pretrained(str(tmp_path / "out")).state_dict()
    changed = {k for k in before if k in after and not torch.equal(before[k], after[k])}
    assert any("language_model" in k and "q_proj" in k for k in changed) and not any(
        "vision_tower" in k for k in changed
    )
    assert all(v.shape == after[k].shape for k, v in before.items() if k in after)  # whole tensors, not shards
    assert len(result["samples"]) >= 1


def test_fsdp_matches_ddp_on_the_same_data(tiny: Path, tmp_path: Path) -> None:
    """The same seed, data and steps: sharding the model must not change what is learned."""
    ddp = DistributedConfig(distributed_strategy="ddp", num_processes=2, distributed_backend="gloo")
    fsdp = DistributedConfig(distributed_strategy="fsdp", num_processes=2, distributed_backend="gloo")
    kept = {"lora_dropout": 0.0}
    a = train_vlm(_params(tiny, tmp_path / "a", distributed=ddp, **kept))
    b = train_vlm(_params(tiny, tmp_path / "b", distributed=fsdp, **kept))
    assert [h["loss"] for h in a["history"]] == pytest.approx([h["loss"] for h in b["history"]], rel=1e-3)


def test_a_fully_sharded_run_checkpoints_and_resumes_to_the_same_result(tiny: Path, tmp_path: Path) -> None:
    fsdp = DistributedConfig(distributed_strategy="fsdp", num_processes=2, distributed_backend="gloo")
    kept = {"lora_dropout": 0.0, "distributed": fsdp, "checkpoint_steps": 2, "keep_checkpoints": True}
    whole = train_vlm(_params(tiny, tmp_path / "whole", **kept))
    checkpoint = tmp_path / "whole" / "out" / "checkpoints" / "checkpoint-2"
    saved = json.loads((checkpoint / "state.json").read_text())
    assert saved["step"] == 2 and saved["strategy"] == "fsdp" and saved["world_size"] == 2
    assert (checkpoint / "trainable.pt").exists() and (checkpoint / "optimizer.pt").exists()

    resumed = train_vlm(_params(tiny, tmp_path / "resumed", resume_from=str(tmp_path / "whole" / "out"), **kept))
    assert resumed["metrics"]["steps"] == 4
    assert [h["step"] for h in resumed["history"]] == [1, 2, 3, 4]  # the first two come from the checkpoint
    assert [h["loss"] for h in resumed["history"]][2:] == pytest.approx(
        [h["loss"] for h in whole["history"]][2:], rel=5e-3
    )


def test_a_checkpoint_resumes_only_with_the_strategy_that_wrote_it(tiny: Path, tmp_path: Path) -> None:
    fsdp = DistributedConfig(distributed_strategy="fsdp", num_processes=2, distributed_backend="gloo")
    ddp = DistributedConfig(distributed_strategy="ddp", num_processes=2, distributed_backend="gloo")
    train_vlm(_params(tiny, tmp_path / "a", distributed=fsdp, checkpoint_steps=2, keep_checkpoints=True))
    with pytest.raises(RuntimeError, match="written by a 'fsdp' run"):
        train_vlm(_params(tiny, tmp_path / "b", distributed=ddp, resume_from=str(tmp_path / "a" / "out")))


def test_the_catalog_offers_the_distribution_fields_for_the_vlm_family() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    fields = {f["key"]: f for f in [*training["fields"], *training["advancedFields"]]}
    assert "vlm" in fields["distributed_strategy"]["showWhen"]["model_type"]
    assert "vlm" in fields["num_processes"]["showWhen"]["model_type"]


def test_deepspeed_is_refused_for_fp16_and_needs_its_package(tiny: Path, tmp_path: Path) -> None:
    ds = DistributedConfig(distributed_strategy="deepspeed", num_processes=2, distributed_backend="gloo")
    with pytest.raises(ValueError, match="fp16"):
        train_vlm(_params(tiny, tmp_path, distributed=ds, mixed_precision="fp16"))
    from backend.core.engines.ml.training import distributed

    if importlib.util.find_spec("deepspeed") is None:
        with pytest.raises(RuntimeError, match="deepspeed"):
            distributed.deepspeed_engine(torch.nn.Linear(1, 1), [], None, None, 2, 1, 1, 0.0)


def test_deepspeed_has_its_own_environment_and_is_offered_in_the_catalog() -> None:
    from backend.core.pipeline.compute.environments import environment_of
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    assert environment_of("training", {"distributed_strategy": "deepspeed"}) == "deepspeed"
    assert environment_of("training", {"distributed_strategy": "ddp"}) == "base"
    training = next(s for s in stage_catalog() if s["id"] == "training")
    fields = {f["key"]: f for f in [*training["fields"], *training["advancedFields"]]}
    option = next(o for o in fields["distributed_strategy"]["options"] if o["value"] == "deepspeed")
    assert not option.get("disabled")
    assert fields["zero_stage"]["default"] == 2
