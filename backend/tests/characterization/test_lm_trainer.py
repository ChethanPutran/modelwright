"""The language-model trainer (on the Hugging Face ``Trainer``): a model built from scratch, and LoRA on a saved one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, train_language_model

from .golden import Recorder, check, check_weights, files, old_checkpoint

WORDS = (
    "red blue green old new small large river stone tree cloud runs falls grows shines near over under the a".split()
)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("corpus") / "corpus.json"
    rows = [{"content": " ".join(WORDS[(i * 3 + k * (i % 5 + 1)) % len(WORDS)] for k in range(30))} for i in range(20)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory: pytest.TempPathFactory) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocabulary = {w: i for i, w in enumerate(["<pad>", "<unk>", "</s>", *WORDS])}
    words = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    folder = tmp_path_factory.mktemp("tokenizer")
    fast = PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>", unk_token="<unk>", eos_token="</s>")
    fast.save_pretrained(str(folder))
    return str(folder)


def _params(corpus: Path, out: Path, **extra: Any) -> LMTrainingParams:
    settings: dict[str, Any] = {
        "init": "scratch",
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "learning_rate": 5e-3,
        "num_epochs": 10,
        "max_steps": 12,
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
        "max_length": 16,
        "weight_decay": 0.01,
        "warmup_ratio": 0.25,
        "validation_split": 0.2,
        "device": "cpu",
        "sample_prompts": ["the red river"],
    }
    return LMTrainingParams(dataset_path=str(corpus), output_dir=str(out), **(settings | extra))


def _run(params: LMTrainingParams, stop_at_step: int = 0) -> dict[str, Any]:
    recorder = Recorder((lambda m: m.get("step") == stop_at_step) if stop_at_step else None)
    result = train_language_model(params, recorder.hooks)
    # The text a sample writes depends on how much randomness training used up; only that one was written is kept.
    result["samples"] = [sample["prompt"] for sample in result["samples"]]
    out = Path(params.output_dir)
    return {"result": result, "reported": recorder.metrics, "files": files(out), "checkpoints": recorder.checkpoints}


def _weights(folder: Path) -> dict[str, torch.Tensor]:
    return load_file(str(folder / "model.safetensors"))


def test_a_complete_run(corpus: Path, tokenizer: str, tmp_path: Path) -> None:
    params = _params(corpus, tmp_path / "out", tokenizer_path=tokenizer)
    check("lm_full", _run(params), tmp_path.parent)
    check_weights("lm_full", _weights(tmp_path / "out"))


def test_stop_then_resume(corpus: Path, tokenizer: str, tmp_path: Path) -> None:
    root = tmp_path.parent  # the corpus, the tokenizer and every run lie under pytest's base folder
    first = _params(corpus, tmp_path / "first", tokenizer_path=tokenizer)
    check("lm_stopped", _run(first, stop_at_step=5), root)
    second = _params(corpus, tmp_path / "second", tokenizer_path=tokenizer, resume_from=str(tmp_path / "first"))
    check("lm_resumed", _run(second), root)
    check_weights("lm_resumed", _weights(tmp_path / "second"))


def test_a_checkpoint_of_the_old_code_resumes(corpus: Path, tokenizer: str, tmp_path: Path) -> None:
    _run(_params(corpus, tmp_path / "first", tokenizer_path=tokenizer), stop_at_step=5)
    (written,) = (tmp_path / "first" / "checkpoints").iterdir()  # the step the stop took effect at
    # training_args.bin is a pickle the Trainer writes and never reads back.
    old = old_checkpoint("lm_old_checkpoint", written, tmp_path / "old" / "checkpoints" / "checkpoint-6", ("*.bin",))
    params = _params(corpus, tmp_path / "out", tokenizer_path=tokenizer, resume_from=str(old.parent.parent))
    check("lm_resumed_old", _run(params), tmp_path.parent)
    check_weights("lm_resumed_old", _weights(tmp_path / "out"))


def test_lora_on_a_saved_model_with_a_weight_average(corpus: Path, tokenizer: str, tmp_path: Path) -> None:
    from backend.core.engines.ml.training.options import OptimExtras

    _run(_params(corpus, tmp_path / "base", tokenizer_path=tokenizer))
    params = _params(
        corpus,
        tmp_path / "out",
        init="pretrained",
        model_name=str(tmp_path / "base"),
        strategy="lora",
        lora_r=4,
        scheduler="cosine",
        extras=OptimExtras(ema_decay=0.9),
    )
    check("lm_lora", _run(params), tmp_path.parent)
    check_weights("lm_lora", _weights(tmp_path / "out"))
    check_weights("lm_lora_adapter", load_file(str(tmp_path / "out" / "lora_adapter" / "adapter_model.safetensors")))
