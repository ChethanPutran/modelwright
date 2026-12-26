"""Token windows of a corpus and how a graph language model is scored on them (training programs and evaluation).

A corpus becomes one stream of ids (texts joined by end-of-text) cut into non-overlapping windows. Causal models see
``block_size + 1`` ids per window and predict each next one (the shift); masked models see ``block_size`` ids with 15 %
of the non-special ones picked by the BERT rule (80 % mask, 10 % random, 10 % kept) and predict those. The validation
windows are a seeded permutation's first share, so evaluation can score exactly the windows training held out.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.text.codec import TokenCodec
from backend.core.engines.ml.runtime.graph_runtime import first_output

IGNORE = -100  # cross-entropy's ignore_index: positions that are not scored
MASK_RATE, MASK_TOKEN_SHARE, RANDOM_TOKEN_SHARE = 0.15, 0.8, 0.1
MAX_LOG_LOSS = 50.0  # perplexity is exp(loss); capped so a diverged model does not overflow
SCORE_BATCH = 64


def token_windows(codec: TokenCodec, texts: list[str], length: int) -> torch.Tensor:
    """The corpus as one stream (texts joined by end-of-text) cut into non-overlapping windows of ``length`` ids."""
    stream: list[int] = []
    for text in texts:
        stream.extend(codec.encode(text))
        if codec.eos_id is not None:
            stream.append(codec.eos_id)
    count = len(stream) // length
    if count == 0:
        raise DataError(f"The corpus has {len(stream)} tokens, fewer than one window of {length}")
    return torch.tensor(stream[: count * length], dtype=torch.long).view(count, length)


def split_windows(count: int, validation_split: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Train and validation window indices; a positive split with two or more windows holds out at least one."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    n_val = int(count * validation_split)
    if n_val == 0 and validation_split > 0 and count > 1:
        n_val = 1
    return order[n_val:], order[:n_val]


def mask_tokens(
    ids: torch.Tensor, codec: TokenCodec, generator: torch.Generator, rate: float = MASK_RATE
) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT masking: inputs with picked tokens replaced (80 % mask, 10 % random, 10 % kept) and labels at those only.

    Special tokens are never picked; a batch with nothing picked gets one picked token, so the loss is defined."""
    assert codec.mask_id is not None
    special = torch.isin(ids, torch.tensor(codec.special_ids, dtype=ids.dtype))
    draw = torch.rand(ids.shape, generator=generator)
    picked = (draw < rate) & ~special
    if not picked.any() and (~special).any():
        picked.view(-1)[torch.where((~special).view(-1), draw.view(-1), 2.0).argmin()] = True
    roll = torch.rand(ids.shape, generator=generator)
    inputs = ids.clone()
    inputs[picked & (roll < MASK_TOKEN_SHARE)] = codec.mask_id
    swap = picked & (roll >= MASK_TOKEN_SHARE) & (roll < MASK_TOKEN_SHARE + RANDOM_TOKEN_SHARE)
    inputs[swap] = torch.randint(0, codec.vocab_size, ids.shape, generator=generator, dtype=ids.dtype)[swap]
    labels = torch.where(picked, ids, torch.full_like(ids, IGNORE))
    return inputs, labels


def inputs_and_labels(
    window: torch.Tensor, causal: bool, codec: TokenCodec, generator: torch.Generator, rate: float = MASK_RATE
) -> tuple[torch.Tensor, torch.Tensor]:
    """What the model sees and what it is scored against: the shift for causal models, BERT masks otherwise."""
    if causal:
        return window[:, :-1], window[:, 1:]
    return mask_tokens(window, codec, generator, rate)


def token_scores(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Summed cross-entropy over the scored positions, how many were scored, and how many were predicted right."""
    flat = logits.reshape(-1, logits.shape[-1]).float()
    target = labels.reshape(-1)
    total = torch.nn.functional.cross_entropy(flat, target, ignore_index=IGNORE, reduction="sum")
    scored = target != IGNORE
    return total, int(scored.sum()), int((flat.argmax(-1)[scored] == target[scored]).sum())


def score_windows(
    forward: Callable[[torch.Tensor], Any],
    windows: torch.Tensor,
    causal: bool,
    codec: TokenCodec,
    seed: int,
    rate: float = MASK_RATE,
    device: Any = "cpu",
) -> dict[str, float]:
    """Loss, perplexity and token accuracy over ``windows`` (masks drawn from ``seed``, the same at every call)."""
    generator = torch.Generator().manual_seed(seed)
    total, tokens, correct = 0.0, 0, 0
    for start in range(0, len(windows), SCORE_BATCH):
        inputs, labels = inputs_and_labels(windows[start : start + SCORE_BATCH], causal, codec, generator, rate)
        summed, count, right = token_scores(first_output(forward(inputs.to(device))), labels.to(device))
        total, tokens, correct = total + float(summed), tokens + count, correct + right
    loss = total / max(tokens, 1)
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, MAX_LOG_LOSS)),
        "token_accuracy": correct / max(tokens, 1),
        "evaluated_tokens": tokens,
    }
