"""Language models trained on two gloo processes (DDP and FSDP; the NCCL runs are in ISSUES.md)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, latest_checkpoint, train_language_model
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.options import DistributedConfig, OptimExtras

SENTENCES = [
    "Volcanoes form where magma from the mantle reaches the surface of the Earth.",
    "Basaltic eruptions produce fluid lava flows that can travel many kilometres.",
    "Explosive eruptions eject ash and pumice high into the atmosphere.",
    "Shield volcanoes have gentle slopes formed by low-viscosity lava.",
]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer

    folder = tmp_path_factory.mktemp("lm")
    rows = [{"text": " ".join(SENTENCES[(i + k) % 4] for k in range(4))} for i in range(40)]
    data = folder / "train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    tok = train_tokenizer(str(data), folder / "tok", "bpe", vocab_size=300, min_frequency=1)["output_path"]
    return str(data), str(tok)


def _params(corpus: tuple[str, str], out: Path, distribution: str, **kw: Any) -> LMTrainingParams:
    data, tok = corpus
    return LMTrainingParams(
        dataset_path=data,
        output_dir=str(out),
        init="scratch",
        tokenizer_path=tok,
        n_layer=1,
        n_embd=32,
        n_head=2,
        batch_size=2,
        max_length=32,
        learning_rate=1e-3,
        num_epochs=kw.pop("num_epochs", 1),
        max_steps=kw.pop("max_steps", 6),
        device="cpu",
        distributed=DistributedConfig(distributed_strategy=distribution, num_processes=2),
        **kw,
    )


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_a_language_model_trains_on_two_processes_and_rank_zero_reports(corpus, tmp_path: Path, strategy: str) -> None:
    reports: list[str] = []
    result = train_language_model(
        _params(corpus, tmp_path / "out", strategy), RunHooks(report=lambda p, m, x: reports.append(m))
    )
    assert result["distributed"] == {
        "strategy": strategy,
        "world_size": 2,
        "num_nodes": 1,
        "num_processes": 2,
        "node_rank": 0,
        "backend": "gloo",
    }
    assert result["metrics"]["steps"] == 6 and result["metrics"]["eval_loss"] > 0
    assert (tmp_path / "out" / "model.safetensors").exists() and (tmp_path / "out" / "training_summary.json").exists()
    assert result["samples"] and sum(m == "Saving model" for m in reports) == 1  # one rank reports


@pytest.mark.parametrize("adapter", [False, True], ids=["full", "lora"])
def test_a_language_model_trains_with_deepspeed(corpus, tmp_path: Path, adapter: bool) -> None:
    pytest.importorskip("deepspeed")
    params = _params(corpus, tmp_path / "out", "deepspeed")
    if adapter:  # LoRA adapts a trained model: make a tiny one first
        train_language_model(_params(corpus, tmp_path / "base", "none"))
        params.init, params.model_name, params.strategy = "pretrained", str(tmp_path / "base"), "lora"
        params.tokenizer_path = ""
    result = train_language_model(params)
    assert result["distributed"]["strategy"] == "deepspeed" and result["distributed"]["world_size"] == 2
    assert result["metrics"]["steps"] == 6 and result["metrics"]["eval_loss"] > 0 and result["samples"]
    assert (tmp_path / "out" / "model.safetensors").exists()


def test_a_deepspeed_run_stops_and_resumes(corpus, tmp_path: Path) -> None:
    pytest.importorskip("deepspeed")
    calls = {"n": 0}
    started = time.time()

    def control() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] > 80 or time.time() - started > 180 else None

    first = _params(corpus, tmp_path / "a", "deepspeed", max_steps=400)
    stopped = train_language_model(first, RunHooks(control=control))
    assert stopped["stopped_early"] and latest_checkpoint(tmp_path / "a") is not None
    again = _params(
        corpus, tmp_path / "b", "deepspeed", max_steps=stopped["metrics"]["steps"] + 2, resume_from=str(tmp_path / "a")
    )
    resumed = train_language_model(again)
    assert resumed["resumed_from"] and resumed["metrics"]["steps"] == stopped["metrics"]["steps"] + 2


def test_one_epoch_is_split_across_the_ranks(corpus, tmp_path: Path) -> None:
    single = train_language_model(_params(corpus, tmp_path / "a", "none", max_steps=0, validation_split=0.0))
    double = train_language_model(_params(corpus, tmp_path / "b", "ddp", max_steps=0, validation_split=0.0))
    assert double["metrics"]["steps"] == pytest.approx(single["metrics"]["steps"] / 2, abs=1)


def test_a_stop_reaches_every_rank_and_the_run_resumes(corpus, tmp_path: Path) -> None:
    started = time.time()
    calls = {"n": 0}

    def control() -> str | None:
        calls["n"] += 1  # the launcher polls every 0.1 s; the timeout only keeps a broken run from hanging the suite
        return "stopped" if calls["n"] > 40 or time.time() - started > 180 else None

    stopped = train_language_model(_params(corpus, tmp_path / "a", "ddp", max_steps=400), RunHooks(control=control))
    assert stopped["stopped_early"] and stopped["metrics"]["steps"] < 400
    checkpoint = latest_checkpoint(tmp_path / "a")
    assert checkpoint is not None and (checkpoint / "optimizer.pt").exists()

    resumed = train_language_model(
        _params(
            corpus, tmp_path / "b", "ddp", max_steps=stopped["metrics"]["steps"] + 2, resume_from=str(tmp_path / "a")
        )
    )
    assert resumed["resumed_from"] == str(checkpoint) and not resumed["stopped_early"]


@pytest.mark.parametrize(
    ("strategy", "kw", "match"),
    [
        ("deepspeed", {"extras": OptimExtras(ema_decay=0.9)}, "EMA"),
        ("deepspeed", {"mixed_precision": "fp16"}, "bf16 or fp32"),
        ("fsdp", {"strategy": "lora"}, "use ddp for a LoRA"),
        ("fsdp", {"extras": OptimExtras(ema_decay=0.9)}, "EMA"),
    ],
)
def test_combinations_it_does_not_run_are_refused_before_spawning(
    corpus, tmp_path: Path, strategy: str, kw: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        train_language_model(_params(corpus, tmp_path / "o", strategy, **kw))


@pytest.mark.parametrize(("written", "resumed"), [("fsdp", "ddp"), ("fsdp", "none"), ("ddp", "fsdp")])
def test_a_checkpoint_resumes_only_with_the_strategy_that_wrote_it(
    corpus, tmp_path: Path, written: str, resumed: str
) -> None:
    checkpoint = tmp_path / "a" / "checkpoints" / "checkpoint-3"
    checkpoint.mkdir(parents=True)
    (checkpoint / ("trainable.pt" if written == "fsdp" else "model.safetensors")).write_bytes(b"")
    with pytest.raises(ValueError, match="resume it with the strategy that wrote it"):
        train_language_model(_params(corpus, tmp_path / "b", resumed, resume_from=str(tmp_path / "a")))


@pytest.mark.parametrize("file", ["pytorch_model_fsdp.bin", "latest"], ids=["fsdp", "deepspeed"])
def test_a_sharded_checkpoint_of_the_earlier_trainer_is_refused(corpus, tmp_path: Path, file: str) -> None:
    checkpoint = tmp_path / "a" / "checkpoints" / "checkpoint-3"
    checkpoint.mkdir(parents=True)
    (checkpoint / file).write_bytes(b"")
    with pytest.raises(ValueError, match="earlier trainer"):
        train_language_model(_params(corpus, tmp_path / "b", "none", resume_from=str(tmp_path / "a")))
