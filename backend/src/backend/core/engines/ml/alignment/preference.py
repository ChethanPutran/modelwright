"""Trains on answers someone already compared: DPO, IPO, SimPO, ORPO, KTO and reward models."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.core.engines.ml.alignment import data, losses
from backend.core.engines.ml.alignment.config import METHODS
from backend.core.engines.ml.alignment.models import (
    REWARD_FILE,
    AlignmentParams,
    Pace,
    batches,
    device_of,
    forward,
    load_model,
    load_tokenizer,
    param_count,
    planned_steps,
    save_model,
    summary,
    with_lora,
)
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.records import CorpusError

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

MEAN_LOGPROB = {"ipo", "simpo", "orpo"}  # these compare the log-probability per token, the others of the answer


class _Examples:
    """The encoded answers of one split, in columns: chosen and rejected, or for KTO the answer and a mismatched one."""

    def __init__(self, records: list[dict[str, Any]], params: AlignmentParams, tok: Any) -> None:
        def encoded(prompt: str, answer: str) -> data.Encoded:
            return data.encode(tok, prompt, answer, params.max_length)

        self.good: list[bool] = []
        if params.settings.method == "kto":
            rows = data.judged(records)
            self.good = [r.good for r in rows]
            others = [*rows[1:], rows[0]]
            columns = (
                [encoded(r.prompt, r.completion) for r in rows],
                [encoded(r.prompt, o.completion) for r, o in zip(rows, others, strict=True)],
            )
        else:
            compared = data.pairs(records)
            columns = (
                [encoded(p.prompt, p.chosen) for p in compared],
                [encoded(p.prompt, p.rejected) for p in compared],
            )
        self.columns = columns
        self.reference: tuple[torch.Tensor, torch.Tensor] | None = None

    def __len__(self) -> int:
        return len(self.columns[0])


class _Learner:
    def __init__(self, params: AlignmentParams, tok: Any, model: nn.Module, device: torch.device) -> None:
        self.params, self.model, self.device = params, model, device
        self.method = params.settings.method
        self.pad = cast(int, tok.pad_token_id)

    def scores(self, rows: Sequence[data.Encoded]) -> torch.Tensor:
        """Each answer's log-probability (summed or per token), or a reward model's score."""
        batch = data.collate(rows, self.pad, self.device)
        logits = forward(self.model, batch.input_ids, batch.attention_mask).logits
        if self.method == "reward_model":
            return cast("torch.Tensor", logits[:, 0].float())
        logp = losses.token_logprobs(logits, batch.input_ids)
        if self.method in MEAN_LOGPROB:
            return losses.masked_mean(logp, batch.answer_mask, 1)
        return (logp * batch.answer_mask).sum(1)

    def both(self, examples: _Examples, rows: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """The scores of both columns in one pass."""
        first, second = examples.columns
        found = self.scores([first[i] for i in rows] + [second[i] for i in rows])
        return found[: len(rows)], found[len(rows) :]

    def remember_reference(self, examples: _Examples, pace: Pace) -> bool:
        """Score every answer with the untrained model once, so no second model is kept. False when stopped."""
        import torch

        size, parts = self.params.batch_size, []
        with torch.no_grad():
            for start in range(0, len(examples), size):
                if not pace.go_on():
                    return False
                parts.append(self.both(examples, range(start, min(start + size, len(examples)))))
        examples.reference = (torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]))
        return True

    def loss(self, examples: _Examples, rows: Sequence[int]) -> tuple[torch.Tensor, float]:
        """(loss, share of rows the model gets right)."""
        import torch

        first, second = self.both(examples, rows)
        beta, margin = self.params.strength, first - second
        zero = torch.zeros_like(first)
        ref_a, ref_b = (r[list(rows)] for r in examples.reference) if examples.reference else (zero, zero)
        if self.method == "kto":
            good = torch.tensor([examples.good[i] for i in rows], device=self.device)
            ratio = first - ref_a
            loss = losses.kto_loss(ratio, good, (second - ref_b).mean().detach(), beta)
            return loss, ((ratio > 0) == good).float().mean().item()
        right = (margin > 0).float().mean().item()
        if self.method == "dpo":
            return losses.dpo_loss(margin, ref_a - ref_b, beta), right
        if self.method == "ipo":
            return losses.ipo_loss(margin, ref_a - ref_b, beta), right
        if self.method == "simpo":
            return losses.simpo_loss(margin, beta, self.params.settings.simpo_margin), right
        if self.method == "orpo":
            return losses.orpo_loss(first, second, beta), right
        return losses.reward_pair_loss(first, second), right

    def evaluate(self, examples: _Examples) -> dict[str, float]:
        import torch

        size, total, right = self.params.batch_size, 0.0, 0.0
        with torch.no_grad():
            for start in range(0, len(examples), size):
                rows = range(start, min(start + size, len(examples)))
                loss, share = self.loss(examples, rows)
                total, right = total + loss.item() * len(rows), right + share * len(rows)
        return {"eval_loss": round(total / len(examples), 4), "eval_accuracy": round(right / len(examples), 4)}


def _validation(records: list[dict[str, Any]], params: AlignmentParams, tok: Any) -> _Examples | None:
    if not records:
        return None
    try:
        return _Examples(records, params, tok)
    except CorpusError:  # e.g. KTO rows that are all good: train without a validation score
        return None


def train_preference(params: AlignmentParams, hooks: RunHooks) -> dict[str, Any]:
    import torch

    method, reward = params.settings.method, params.settings.method == "reward_model"
    torch.manual_seed(params.seed)
    out_dir, device = Path(params.output_dir), device_of(params.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    hooks.report(2, "Loading dataset", {})
    train_rows, val_rows = data.load_split(params.dataset_path, params.validation_split)
    tok = load_tokenizer(params.model_name)
    examples, held_out = _Examples(train_rows, params, tok), _validation(val_rows, params, tok)

    hooks.report(5, f"Loading {params.model_name}", {})
    model = load_model(params.model_name, device, reward=reward, full_precision=params.strategy == "full")
    if reward:
        cast(Any, model).config.pad_token_id = tok.pad_token_id  # it scores the last token that is not padding
    lora = None
    if params.strategy == "lora":
        model, lora = with_lora(model, params, reward=reward)
    counts, steps = param_count(model), planned_steps(len(examples), params)
    learner, pace = _Learner(params, tok, model, device), Pace(hooks, steps)
    if METHODS[method].needs_reference:
        hooks.report(8, "Scoring the answers with the model before training", {})
        for part in filter(None, (examples, held_out)):
            if not learner.remember_reference(part, pace):
                break

    began, seen, done = time.monotonic(), 0.0, 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=params.learning_rate, weight_decay=0.0)
    for step, rows in enumerate(batches(len(examples), params.batch_size, steps, params.seed), 1):
        if not pace.go_on():
            break
        loss, right = learner.loss(examples, rows)
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(trainable, params.grad_clip or float("inf"))
        optimizer.step()
        done, seen = step, seen + loss.item()
        pace.step(step, loss=loss.item(), accuracy=right)

    metrics: dict[str, Any] = {
        "train_loss": round(seen / max(1, done), 4),
        "steps": done,
        "examples": len(examples),
        "train_seconds": round(time.monotonic() - began - pace.paused_seconds, 1),
    }
    if held_out is not None and not pace.stopped:
        hooks.report(92, "Evaluating on the validation split", {})
        metrics |= learner.evaluate(held_out)
    hooks.report(95, "Saving model", {})
    save_model(model, tok, out_dir, lora)
    if reward:  # not a ``model_path``: a later step must not take it for a language model
        (out_dir / REWARD_FILE).write_text(json.dumps({"base_model": params.model_name}), encoding="utf-8")
        return summary(params, pace, counts, lora, metrics, reward_model_path=str(out_dir))
    return summary(params, pace, counts, lora, metrics, model_path=str(out_dir))


__all__ = ["train_preference"]
