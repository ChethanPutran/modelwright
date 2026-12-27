"""The reward of a sampled answer: the dataset's answer, a trained reward model or a language model as judge."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import cast

from backend.core.engines.ml.alignment.config import AlignmentSettings
from backend.core.engines.ml.alignment.data import Prompt, collate, encode
from backend.core.engines.ml.alignment.judge import Judge
from backend.core.engines.ml.alignment.models import REWARD_FILE, device_of, forward, load_model, load_tokenizer

RewardFn = Callable[[Sequence[Prompt], Sequence[str]], list[float]]

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
MARKER = "####"  # GSM8K puts the final answer after it


def final_answer(text: str) -> str:
    """What a worked solution ends with: after ``####``, in ``\\boxed{}``, else its last number or last line."""
    if MARKER in text:
        text = text.rsplit(MARKER, 1)[1]
    elif boxed := BOXED.findall(text):
        text = boxed[-1]
    if numbers := NUMBER.findall(text):
        return cast(str, numbers[-1])
    lines = text.strip().splitlines()
    return lines[-1].strip() if lines else ""


def same_answer(given: str, right: str) -> bool:
    a, b = final_answer(given), final_answer(right)
    try:
        return Decimal(a.replace(",", "")) == Decimal(b.replace(",", ""))
    except InvalidOperation:
        return bool(b) and a.casefold().rstrip(".") == b.casefold().rstrip(".")


def answer_match(prompts: Sequence[Prompt], answers: Sequence[str]) -> list[float]:
    return [float(same_answer(given, p.answer)) for p, given in zip(prompts, answers, strict=True)]


class RewardModel:
    def __init__(self, folder: str, max_length: int, batch_size: int, device: str) -> None:
        if not (Path(folder) / REWARD_FILE).is_file():
            raise ValueError(f"{folder} is not a reward model; train one with the Reward model method first")
        self.device = device_of(device)
        self.tok = load_tokenizer(folder)
        self.model = load_model(folder, self.device, reward=True)
        self.max_length, self.batch_size = max_length, batch_size

    def __call__(self, prompts: Sequence[Prompt], answers: Sequence[str]) -> list[float]:
        import torch

        rows = [encode(self.tok, p.prompt, a, self.max_length) for p, a in zip(prompts, answers, strict=True)]
        out: list[float] = []
        for start in range(0, len(rows), self.batch_size):
            batch = collate(rows[start : start + self.batch_size], cast(int, self.tok.pad_token_id), self.device)
            with torch.no_grad():
                scores = forward(self.model, batch.input_ids, batch.attention_mask).logits
            out.extend(scores[:, 0].float().tolist())
        return out


def reward_function(settings: AlignmentSettings, max_length: int, batch_size: int, device: str) -> RewardFn:
    if settings.reward_source == "answer_match":
        return answer_match
    if settings.reward_source == "reward_model":
        if not settings.reward_model:
            raise ValueError("No reward model: connect a Fine-tuning step with the Reward model method, or choose one")
        return RewardModel(settings.reward_model, max_length, batch_size, device)
    judge = Judge(settings.judge_model, settings.judge_criteria, batch_size, device)
    return lambda prompts, answers: judge.rate([p.prompt for p in prompts], answers)


__all__ = ["RewardFn", "RewardModel", "answer_match", "final_answer", "reward_function", "same_answer"]
