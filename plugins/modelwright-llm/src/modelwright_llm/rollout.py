"""Trains on answers the model samples itself, scored by a reward: PPO, GRPO, Dr. GRPO, GSPO and RLOO.

Each step samples ``num_generations`` answers for a batch of prompts, scores them, and moves the model towards the
better ones, while a KL term can keep it near the model it started from.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from modelwright_llm import data, losses
from modelwright_llm.models import (
    Pace,
    Reference,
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
from modelwright_llm.rewards import reward_function
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.finetuning_methods import AlignmentParams

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

SAMPLES_SHOWN = 3
RECENT_STEPS = 10  # the reward a run ends with is averaged over this many steps


@dataclass
class Rollout:
    """Sampled answers: prompts padded on the left, answers on the right. Per-token values are of the answer only."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    mask: torch.Tensor  # [B, T] the answer's tokens, its end token included
    prompt_width: int
    texts: list[str]


class _Actor:
    """The policy, with PPO's value head on its last hidden state."""

    def __init__(self, params: AlignmentParams, tok: Any, model: nn.Module, device: torch.device) -> None:
        import torch

        self.params, self.tok, self.model, self.device = params, tok, model, device
        self.settings = params.settings
        self.value_head: nn.Linear | None = None
        if self.settings.method == "ppo":
            width = int(cast(Any, model).config.get_text_config().hidden_size)
            self.value_head = torch.nn.Linear(width, 1).to(device)
            torch.nn.init.zeros_(self.value_head.weight)
            torch.nn.init.zeros_(self.value_head.bias)

    def sample(self, prompts: Sequence[data.Prompt]) -> Rollout:
        """``num_generations`` answers per prompt, drawn from the model's own distribution (no top-k or top-p cut), so
        the probabilities the losses compare are the ones the answers were drawn with."""
        import torch

        limit, pad = self.params.max_length, cast(int, self.tok.pad_token_id)
        rows = [data.encode_prompt(self.tok, p.prompt)[-limit:] for p in prompts]
        width = max(map(len, rows))
        ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device)
        attention = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device)
        with torch.no_grad():
            full = cast(Any, self.model).generate(
                input_ids=ids,
                attention_mask=attention,
                do_sample=True,
                temperature=self.settings.temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                num_return_sequences=self.settings.num_generations,
                max_new_tokens=self.settings.max_new_tokens,
                pad_token_id=pad,
            )
        answer = full[:, width:]
        ended = (answer == self.tok.eos_token_id) if self.tok.eos_token_id is not None else torch.zeros_like(answer) > 0
        mask = (ended.cumsum(1) - ended.long() == 0).float()  # up to and including the first end token
        attention = attention.repeat_interleave(self.settings.num_generations, 0)
        texts = [
            cast(str, self.tok.decode(row[keep.bool()], skip_special_tokens=True)).strip()
            for row, keep in zip(answer, mask, strict=True)
        ]
        return Rollout(full, torch.cat([attention, mask.long()], 1), mask, width, texts)

    def look(self, model: nn.Module, rollout: Rollout, value: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(log-probability, value) of each answer token; no value without a value head."""
        head = self.value_head if value else None
        extra = {"output_hidden_states": True} if head is not None else {}
        out = forward(model, rollout.input_ids, rollout.attention_mask, **extra)
        start = rollout.prompt_width - 1  # the position that predicts the first answer token
        logp = losses.token_logprobs(out.logits, rollout.input_ids, self.settings.temperature)[:, start:]
        if head is None:
            return logp, None
        return logp, head(out.hidden_states[-1][:, start:-1].float()).squeeze(-1)

    def parameters(self) -> list[torch.nn.Parameter]:
        own = [p for p in self.model.parameters() if p.requires_grad]
        return own + (list(self.value_head.parameters()) if self.value_head is not None else [])


def _update(
    actor: _Actor,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    rewards: torch.Tensor,
    reference: Reference | None,
) -> dict[str, float]:
    """Learn from one batch of scored answers; returns its loss and KL."""
    import torch

    s, params, mask = actor.settings, actor.params, rollout.mask
    with torch.no_grad():
        old, old_values = actor.look(actor.model, rollout)
        ref = None
        if reference is not None:
            with reference.model() as start:
                ref, _ = actor.look(start, rollout, value=False)
    if old_values is not None:
        last = (mask.cumsum(1) == mask.sum(1, keepdim=True)).float() * mask  # the reward arrives with the last token
        advantage, returns = losses.advantages_and_returns(last * rewards.unsqueeze(1), old_values, mask)
        mean = losses.masked_mean(advantage, mask)
        spread = losses.masked_mean((advantage - mean).square(), mask).sqrt()
        advantage = (advantage - mean) / (spread + losses.EPS)
    else:
        advantage, returns = losses.group_advantages(rewards, s.num_generations, s.method), None
    epochs = 1 if s.method == "rloo" else s.update_epochs  # REINFORCE is only right for fresh answers
    total = kl_seen = 0.0
    for _ in range(epochs):
        logp, values = actor.look(actor.model, rollout)
        if values is not None and old_values is not None and returns is not None:
            policy = losses.masked_mean(losses.clipped_objective((logp - old).exp(), advantage, s.clip_range), mask)
            loss = policy + s.value_coef * losses.value_loss(values, old_values, returns, mask, s.clip_range)
        else:
            loss = losses.group_loss(s.method, logp, old, mask, advantage, s.clip_range, s.max_new_tokens)
        if ref is not None:
            kl = losses.reference_kl(logp, ref, mask)
            loss, kl_seen = loss + params.strength * kl, kl.item()
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(actor.parameters(), params.grad_clip or float("inf"))
        optimizer.step()
        total += loss.item()
    return {"loss": total / epochs, "kl": kl_seen}


def train_rollout(params: AlignmentParams, hooks: RunHooks) -> dict[str, Any]:
    import torch

    s = params.settings
    if s.method != "ppo" and s.num_generations < 2:  # noqa: PLR2004
        raise ValueError(f"{s.method} compares answers to the same prompt: sample at least 2 (num_generations)")
    torch.manual_seed(params.seed)
    out_dir, device = Path(params.output_dir), device_of(params.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    hooks.report(2, "Loading dataset", {})
    rows, _ = data.load_split(params.dataset_path, 0.0)
    questions = data.prompts(rows, need_answer=s.reward_source == "answer_match")
    tok = load_tokenizer(params.model_name)
    hooks.report(4, "Loading the reward", {})
    reward_of = reward_function(s, params.max_length + s.max_new_tokens, params.batch_size, params.device)
    hooks.report(6, f"Loading {params.model_name}", {})
    model = load_model(params.model_name, device, full_precision=params.strategy == "full")
    lora = None
    if params.strategy == "lora":
        model, lora = with_lora(model, params)
    counts, steps = param_count(model), planned_steps(len(questions), params)
    reference = Reference(model, lora is not None) if params.strength > 0 else None
    actor, pace = _Actor(params, tok, model, device), Pace(hooks, steps)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=params.learning_rate, weight_decay=0.0)

    began, seen, reward_history = time.monotonic(), 0.0, []
    samples: list[dict[str, Any]] = []
    for step, chosen in enumerate(batches(len(questions), params.batch_size, steps, params.seed), 1):
        if not pace.go_on():
            break
        asked = [questions[i] for i in chosen]
        rollout = actor.sample(asked)
        repeated = [p for p in asked for _ in range(s.num_generations)]
        scores = reward_of(repeated, rollout.texts)
        result = _update(actor, optimizer, rollout, torch.tensor(scores, device=device), reference)
        reward = sum(scores) / len(scores)
        seen += result["loss"]
        reward_history.append(reward)
        samples = [
            {"prompt": p.prompt, "output": t, "reward": round(r, 4)}
            for p, t, r in list(zip(repeated, rollout.texts, scores, strict=True))[:SAMPLES_SHOWN]
        ]
        length = rollout.mask.sum(1).mean().item()
        pace.step(step, reward=reward, loss=result["loss"], kl=result["kl"], answer_tokens=length)

    recent = reward_history[-RECENT_STEPS:]
    metrics = {
        "train_loss": round(seen / max(1, len(reward_history)), 4),
        "steps": len(reward_history),
        "examples": len(questions),
        "train_seconds": round(time.monotonic() - began - pace.paused_seconds, 1),
        **(
            {"reward_first": round(reward_history[0], 4), "reward_mean": round(sum(recent) / len(recent), 4)}
            if recent
            else {}
        ),
    }
    hooks.report(95, "Saving model", {})
    save_model(model, tok, out_dir, lora)
    if samples:
        (out_dir / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    return summary(params, pace, counts, lora, metrics, model_path=str(out_dir), samples=samples)


__all__ = ["train_rollout"]
