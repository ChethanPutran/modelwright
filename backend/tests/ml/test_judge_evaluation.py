"""A judge model in the Evaluation step: predictions and a language model's answers rated by a registered judge."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from backend.core.engines.ml.evaluation.judges import JUDGES, JudgeError, JudgeSpec, Judging
from backend.core.engines.ml.evaluation.predictions import PredictionsError, score_predictions


class LongerIsBetter:
    """Rates an answer by its length."""

    def __init__(self, model: str, criteria: str) -> None:
        if model == "missing":
            raise OSError("no such model")

    def rate(self, prompts: Sequence[str], answers: Sequence[str]) -> list[float]:
        return [min(1.0, len(a) / 10) for a in answers]

    def compare(self, prompts: Sequence[str], first: Sequence[str], second: Sequence[str]) -> list[float]:
        return [float(len(a) > len(b)) for a, b in zip(first, second, strict=True)]


@pytest.fixture
def judge() -> Iterator[Judging]:
    saved = {name: JUDGES.get(name) for name in JUDGES}
    for name in saved:
        JUDGES.unregister(name)
    JUDGES.register("test", JudgeSpec("test", "Test judge", LongerIsBetter))
    yield Judging("some/judge", "long")
    JUDGES.unregister("test")
    for name, spec in saved.items():
        JUDGES.register(name, spec)


def _tiny_language_model(folder: Path) -> tuple[str, str]:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = ["<pad>", "<eos>", "<unk>", "the", "cat", "a", "dog", "sat", "on", "mat"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(folder / "model")
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(words), n_positions=64, n_embd=16, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=1
    )
    GPT2LMHeadModel(config).save_pretrained(folder / "model")
    data = folder / "texts.jsonl"
    data.write_text("\n".join([json.dumps({"text": "the cat sat on the mat the dog sat"})] * 4), encoding="utf-8")
    return str(folder / "model"), str(data)


def _file(tmp_path: Path, rows: list[dict[str, str]]) -> str:
    path = tmp_path / "answers.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return str(path)


def test_answers_without_a_reference_are_rated(tmp_path: Path, judge: Judging) -> None:
    rows = [{"prompt": "q", "prediction": "aaaaa"}, {"prompt": "r", "prediction": "aaaaaaaaaa"}]
    result = score_predictions(_file(tmp_path, rows), judging=judge)
    assert result["metrics"] == {"judge_score": 0.75, "evaluated_samples": 2}
    assert [r["judge_score"] for r in result["samples"]] == [0.5, 1.0]


def test_with_references_the_judge_also_compares(tmp_path: Path, judge: Judging) -> None:
    rows = [
        {"prompt": "q", "prediction": "a cat sat", "reference": "a cat"},
        {"prompt": "r", "prediction": "dog", "reference": "a dog"},
    ]
    metrics = score_predictions(_file(tmp_path, rows), judging=judge)["metrics"]
    assert metrics["judge_win_rate"] == 0.5
    assert metrics["rouge_l"] > 0 and "bleu" in metrics


def test_what_cannot_be_judged(tmp_path: Path, judge: Judging) -> None:
    with pytest.raises(PredictionsError, match="need a judge model"):
        score_predictions(_file(tmp_path, [{"prompt": "q", "prediction": "a"}]))
    with pytest.raises(PredictionsError, match="needs the prompt"):
        score_predictions(_file(tmp_path, [{"prediction": "a", "reference": "a"}]), judging=judge)
    with pytest.raises(PredictionsError, match="text predictions"):
        score_predictions(_file(tmp_path, [{"scores": {"a": 1.0}, "reference": "a"}]), judging=judge)
    with pytest.raises(PredictionsError, match="could not judge"):
        score_predictions(_file(tmp_path, [{"prompt": "q", "prediction": "a"}]), judging=Judging("missing", "long"))


def test_a_language_models_answers_are_rated(tmp_path: Path, judge: Judging) -> None:
    from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model

    model, data = _tiny_language_model(tmp_path)
    result = evaluate_language_model(model, data, max_length=16, prompts=["the cat", "a dog"], judging=judge)
    assert 0 <= result["metrics"]["judge_score"] <= 1
    assert len(result["samples"]) == 2 and "judge_score" in result["samples"][0]


def test_without_the_plugin_the_run_says_so() -> None:
    saved = {name: JUDGES.get(name) for name in JUDGES}
    for name in saved:
        JUDGES.unregister(name)
    try:
        with pytest.raises(JudgeError, match="Language-model tuning plugin"):
            Judging("m", "c").score(["q"], ["a"])
    finally:
        for name, spec in saved.items():
            JUDGES.register(name, spec)
