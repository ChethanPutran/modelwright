"""Fine-tuning that changes few weights or none: QLoRA, prompt and prefix tuning, step-by-step unfreezing and
gradient checkpointing (``modalities/text/adapters.py``, ``training/unfreeze.py``)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from backend.core.engines.ml.modalities.text.adapters import STRATEGIES, qlora_available
from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model, load_model_any
from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, train_language_model
from backend.core.engines.ml.optimization.optimize import optimize_model
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.prompt_runtime import (
    PromptedLM,
    is_prompt_model,
    load_prompt_model,
    refuse_prompt_model,
)
from backend.core.engines.ml.serving.deploy import build_context
from backend.core.engines.ml.training.unfreeze import Unfreezing, stages
from backend.core.features.registry.model_files import describe_model
from backend.core.pipeline.engine.resource_estimate import shape_of_dir

# Four-bit weights are packed for CPUs with AVX-512 in blocks of 64 inputs, so no layer may be narrower.
WIDTH = 64
WORDS = "red blue green one two three cat dog bird sees likes and".split()
WEIGHTS = "model.safetensors"


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A tiny GPT-2 with three blocks and a word tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    folder = tmp_path_factory.mktemp("base")
    vocab = {w: i for i, w in enumerate(["<pad>", "<eos>", "<unk>", *WORDS])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(folder)
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(vocab), n_positions=64, n_embd=WIDTH, n_layer=3, n_head=2, bos_token_id=1, eos_token_id=1
    )
    model = GPT2LMHeadModel(config)
    # It knows two kinds of sentence, so a learned prompt has something to choose between.
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3)
    known = [
        "red cat sees blue dog and likes green cat",
        "three bird one two likes likes sees one red",
        "two dog green red two and one bird two",
    ]
    ids = torch.tensor([[vocab[w] for w in s.split()] for s in known])
    for _ in range(60):
        model(input_ids=ids, labels=ids).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    model.save_pretrained(folder)
    return str(folder)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("corpus") / "texts.jsonl"
    rows = [
        {"text": f"red {a} sees blue {b} and likes green {a}"} for a in ("cat", "dog", "bird") for b in ("cat", "dog")
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows * 12), encoding="utf-8")
    return str(path)


def _params(base: str, corpus: str, out: Path, **changes: Any) -> LMTrainingParams:
    settings: dict[str, Any] = {
        "max_steps": 30,
        "num_epochs": 20,
        "batch_size": 8,
        "max_length": 16,
        "learning_rate": 2e-2,
    }
    return LMTrainingParams(
        dataset_path=corpus, output_dir=str(out), model_name=base, device="cpu", **(settings | changes)
    )


def _fell(result: dict[str, Any]) -> bool:
    losses = [row["loss"] for row in result["history"] if "loss" in row]
    return bool(losses[-1] < losses[0] - 0.1)


@pytest.mark.parametrize("strategy", ["prompt_tuning", "prefix_tuning"])
def test_a_learned_prompt_leaves_the_model_alone_and_works_everywhere(
    tmp_path: Path, base: str, corpus: str, strategy: str
) -> None:
    out = tmp_path / "out"
    result = train_language_model(_params(base, corpus, out, strategy=strategy, virtual_tokens=6, learning_rate=0.1))
    assert _fell(result) and result["prompt"] == {"kind": strategy, "tokens": 6} and result["lora"] is None
    per_token = WIDTH if strategy == "prompt_tuning" else 2 * 3 * WIDTH  # a vector, or a key and a value per layer
    assert result["parameters"]["trainable"] == 6 * per_token
    before, after = load_file(f"{base}/{WEIGHTS}"), load_file(out / "base" / WEIGHTS)
    assert all(torch.equal(before[k], after[k]) for k in before)

    # moved elsewhere, as a download or a container has it
    moved = out.rename(tmp_path / "moved")
    assert is_prompt_model(moved) and not (moved / "config.json").exists()
    report = evaluate_language_model(str(moved), corpus, max_length=16)
    assert (
        report["metrics"]["perplexity"] < evaluate_language_model(base, corpus, max_length=16)["metrics"]["perplexity"]
    )
    assert report["samples"][0]["output"]
    model, _, _ = load_model_any(str(moved))
    x = torch.randint(3, 12, (1, 5))
    with torch.no_grad():
        assert torch.equal(model(input_ids=x).logits, load_prompt_model(moved).eval()(input_ids=x).logits)

    context = build_context(str(moved), tmp_path / "ctx")
    assert "server_metrics.py prompt_runtime.py /app/" in (context / "Dockerfile").read_text()
    assert (context / "prompt_runtime.py").is_file() and (context / "model" / "base" / WEIGHTS).is_file()
    assert describe_model(str(moved))["kind"] == "language_model" and shape_of_dir(moved) == shape_of_dir(Path(base))
    with pytest.raises(ValueError, match="cannot be optimized"):
        optimize_model(str(moved), tmp_path / "small", "quantization")
    with pytest.raises(ValueError, match="cannot be trained further"):
        train_language_model(_params(str(moved), corpus, tmp_path / "more"))
    refuse_prompt_model(base, "optimized")


@pytest.mark.parametrize("kind", ["prompt_tuning", "prefix_tuning"])
@pytest.mark.parametrize("family", ["gpt2", "llama"])
def test_generation_with_a_cache_equals_whole_passes(base: str, kind: str, family: str) -> None:
    """peft gets this wrong with transformers 5: it inserts the prompt again at every step (ISS-0630)."""
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(1)
    if family == "gpt2":
        model: Any = AutoModelForCausalLM.from_pretrained(base)
    else:
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=15,
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=48,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
            )
        )
    prompted = PromptedLM(model, kind, 5).eval()
    with torch.no_grad():
        prompted.learned.mul_(20)  # strong enough to change the answers
    ids = torch.randint(3, 15, (2, 6))
    made = prompted.generate(ids, max_new_tokens=12, min_new_tokens=12, do_sample=False, pad_token_id=0)
    expected = ids
    for _ in range(12):
        scores = prompted(expected).logits[:, -1].clone()
        scores[:, 1] = -torch.inf  # min_new_tokens keeps the end token out
        expected = torch.cat([expected, scores.argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(made, expected)
    plain = model.generate(
        ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, min_new_tokens=12, do_sample=False, pad_token_id=0
    )
    assert not torch.equal(made, plain)


def test_a_plain_model_has_no_prompt_file_in_its_image(tmp_path: Path, base: str) -> None:
    context = build_context(base, tmp_path / "ctx")
    assert "server_metrics.py /app/" in (context / "Dockerfile").read_text()
    assert not (context / "prompt_runtime.py").exists()


@pytest.mark.skipif(not qlora_available(), reason="bitsandbytes is not installed (the qlora extra)")
def test_qlora_trains_on_four_bits_and_saves_the_full_model(tmp_path: Path, base: str, corpus: str) -> None:
    result = train_language_model(_params(base, corpus, tmp_path / "q", strategy="qlora", lora_dropout=0.0))
    assert _fell(result) and Path(result["lora"]["adapter_path"]).is_dir()
    before, after = load_file(f"{base}/{WEIGHTS}"), load_file(tmp_path / "q" / WEIGHTS)
    assert before.keys() == after.keys() and all(after[k].dtype == before[k].dtype for k in before)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {f"transformer.h.{i}.attn.c_attn.weight" for i in range(3)}
    model, _, info = load_model_any(str(tmp_path / "q"))
    assert not info and not any("4bit" in type(m).__name__ for m in model.modules())


def test_qlora_without_its_package_says_what_to_install(
    tmp_path: Path, base: str, corpus: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backend.core.engines.ml.modalities.text.adapters.qlora_available", lambda: False)
    with pytest.raises(ValueError, match="--extra qlora"):
        train_language_model(_params(base, corpus, tmp_path / "q", strategy="qlora"))


def test_blocks_open_from_the_last_to_the_first(base: str) -> None:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base)
    names = {id(p): n for n, p in model.named_parameters()}
    groups = [{names[id(p)] for p in g} for g in stages(model)]
    assert "transformer.ln_f.weight" in groups[0] and "transformer.h.2.attn.c_attn.weight" in groups[0]
    assert "transformer.h.0.attn.c_attn.weight" in groups[2]
    assert groups[3] == {"transformer.wte.weight", "transformer.wpe.weight"}
    assert sum(len(g) for g in groups) == len(names)

    unfreezing = Unfreezing(model, every=10)
    assert unfreezing.at(0) and not unfreezing.at(9) and unfreezing.open == 1
    assert {n for n, p in model.named_parameters() if p.requires_grad} == groups[0]
    assert unfreezing.at(25) and unfreezing.open == 3
    assert unfreezing.at(1000) and all(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="list of blocks"):
        stages(torch.nn.Linear(2, 2))


@pytest.mark.parametrize("optimizer", ["adamw", "adam"])
def test_a_block_that_never_opened_keeps_its_weights(tmp_path: Path, base: str, corpus: str, optimizer: str) -> None:
    messages: list[str] = []
    hooks = RunHooks(report=lambda _p, message, _x: messages.append(message))
    result = train_language_model(
        _params(
            base,
            corpus,
            tmp_path / "u",
            strategy="full",
            unfreeze_every=5,
            max_steps=10,
            optimizer=optimizer,
            weight_decay=0.1,
        ),
        hooks,
    )
    before, after = load_file(f"{base}/{WEIGHTS}"), load_file(tmp_path / "u" / WEIGHTS)
    changed = {
        k.split(".")[2] if ".h." in k else k.split(".")[1] for k in before if not torch.equal(before[k], after[k])
    }
    assert changed == {"2", "1", "ln_f"} and result["unfrozen_groups"] == 2
    assert "Training 2 of 4 groups of layers" in messages


@pytest.mark.parametrize("strategy", ["full", "lora", "prompt_tuning"])
def test_gradient_checkpointing_changes_memory_not_results(
    tmp_path: Path, base: str, corpus: str, strategy: str
) -> None:
    runs = [
        train_language_model(
            _params(
                base,
                corpus,
                tmp_path / str(on),
                strategy=strategy,
                max_steps=5,
                lora_dropout=0.0,
                learning_rate=1e-3,
                gradient_checkpointing=on,
            )
        )
        for on in (False, True)
    ]
    assert runs[0]["metrics"]["train_loss"] == pytest.approx(runs[1]["metrics"]["train_loss"], abs=0.05)
    assert [r["gradient_checkpointing"] for r in runs] == [False, True]


@pytest.mark.parametrize("strategy,extra", [("prompt_tuning", {}), ("full", {"unfreeze_every": 6})])
def test_a_stopped_run_resumes(tmp_path: Path, base: str, corpus: str, strategy: str, extra: dict[str, int]) -> None:
    calls = {"n": 0}

    def control() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] >= 8 else None

    out = tmp_path / "out"
    stopped = train_language_model(
        _params(base, corpus, out, strategy=strategy, max_steps=14, **extra), RunHooks(control=control)
    )
    assert stopped["stopped_early"] and stopped["metrics"]["steps"] == 8
    resumed = train_language_model(
        _params(base, corpus, out, strategy=strategy, max_steps=14, resume_from=str(out), **extra)
    )
    assert resumed["metrics"]["steps"] == 14 and resumed["resumed_from"].endswith("checkpoint-8")
    assert resumed["unfrozen_groups"] == (3 if extra else None)


def test_settings_that_do_not_fit_together_are_explained(tmp_path: Path, base: str, corpus: str) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"strategy": "lora", "unfreeze_every": 5}, "for full fine-tuning"),
        ({"strategy": "prefix_tuning", "gradient_checkpointing": True}, "gradient checkpointing drops"),
        ({"strategy": "prompt_tuning", "objective": "masked"}, "writes text"),
        ({"strategy": "prompt_tuning", "virtual_tokens": 60}, "do not fit the 64 positions"),
        ({"strategy": "lora", "init": "scratch"}, "adapts a trained model"),
        ({"strategy": "adapter"}, "Unknown strategy"),
    ]
    for changes, message in cases:
        with pytest.raises(ValueError, match=message):
            train_language_model(_params(base, corpus, tmp_path / "bad", **changes))


def _step(base: str, corpus: str, out: Path, **config: Any) -> Any:
    from backend.common.job_models import FinetuningJob

    job = FinetuningJob()
    job.dataset_config.dataset_path = corpus
    job.base_model_config.model_path = base
    job.base_model_config.model_type = "gpt2"
    job.config.output_model_path = str(out)
    job.config.max_steps, job.config.max_length = 2, 16
    for key, value in config.items():
        setattr(job.config, key, value)
    return job


def test_the_step_passes_its_settings_on(tmp_path: Path, base: str, corpus: str) -> None:
    from backend.core.features.stages.finetuning import FinetuningHandler

    job = _step(
        base, corpus, tmp_path / "p", strategy_type="prompt_tuning", virtual_tokens=7, gradient_checkpointing=True
    )
    result = asyncio.run(FinetuningHandler().execute(job))
    assert result["prompt"]["tokens"] == 7 and result["gradient_checkpointing"] and is_prompt_model(tmp_path / "p")

    job = _step(base, corpus, tmp_path / "f", strategy_type="full_finetune", unfreeze_every=1)
    assert asyncio.run(FinetuningHandler().execute(job))["unfrozen_groups"] == 2

    for config, message in (
        ({"strategy_type": "prefix_tuning", "method": "dpo"}, "works with the SFT method only"),
        ({"strategy_type": "full", "method": "dpo", "unfreeze_every": 2}, "work with the SFT method"),
        ({"strategy_type": "adapter"}, "is not supported"),
    ):
        with pytest.raises(ValueError, match=message):
            asyncio.run(FinetuningHandler().execute(_step(base, corpus, tmp_path / "x", **config)))


def test_the_form_offers_every_strategy() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    stage = next(s for s in stage_catalog() if s["id"] == "finetuning")
    options = next(f for f in stage["fields"] if f["key"] == "strategy_type")["options"]
    assert [o["value"] for o in options if not o.get("disabled")] == [
        k for k in STRATEGIES if k != "qlora" or qlora_available()
    ]
