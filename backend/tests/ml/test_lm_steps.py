"""What the language-model trainer does between optimizer steps: which checkpoints it keeps, and what a step's loss is."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, latest_checkpoint, train_language_model
from backend.core.engines.ml.runtime.hooks import RunHooks


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer

    folder = tmp_path_factory.mktemp("steps")
    text = "Volcanoes form where magma from the mantle reaches the surface of the Earth and cools into rock."
    data = folder / "train.jsonl"
    data.write_text("\n".join(json.dumps({"text": text}) for _ in range(40)), encoding="utf-8")
    tok = train_tokenizer(str(data), folder / "tok", "wordpiece", vocab_size=200, min_frequency=1)["output_path"]
    return str(data), str(tok)


def _params(corpus: tuple[str, str], out: Path, **extra: Any) -> LMTrainingParams:
    data, tok = corpus
    settings: dict[str, Any] = {
        "init": "scratch",
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "batch_size": 2,
        "max_length": 16,
        "max_steps": 6,
        "num_epochs": 20,
        "device": "cpu",
    }
    return LMTrainingParams(dataset_path=data, output_dir=str(out), tokenizer_path=tok, **(settings | extra))


def _kept(out: Path) -> list[str]:
    return sorted(p.name for p in (out / "checkpoints").glob("checkpoint-*"))


def test_only_the_newest_checkpoints_are_kept(corpus, tmp_path: Path) -> None:
    train_language_model(_params(corpus, tmp_path, checkpoint_steps=2, save_total_limit=2, keep_checkpoints=True))
    assert _kept(tmp_path) == ["checkpoint-4", "checkpoint-6"]


def test_a_stop_at_the_last_step_keeps_a_checkpoint(corpus, tmp_path: Path) -> None:
    stop: list[str] = []
    hooks = RunHooks(
        report=lambda p, m, x: stop.append("now") if x.get("step") == 5 else None,
        control=lambda: "stopped" if stop else None,
    )
    result = train_language_model(_params(corpus, tmp_path), hooks)
    assert result["stopped_early"] and result["checkpoint"] == str(latest_checkpoint(tmp_path))
    assert _kept(tmp_path) == ["checkpoint-6"]


def test_a_masked_model_averages_the_loss_of_a_step(corpus, tmp_path: Path) -> None:
    """The Hugging Face Trainer added up a masked model's accumulated losses instead of averaging them (ISS-0667)."""
    result = train_language_model(
        _params(corpus, tmp_path, objective="masked", gradient_accumulation_steps=4, learning_rate=1e-5)
    )
    vocabulary = 200
    assert 0 < result["metrics"]["train_loss"] < 1.3 * math.log(vocabulary)
