"""Scoring an encoder-decoder graph on its sources and their target texts: the seq2seq program's validation and the evaluation
stage use the same function (C2, C3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from backend.core.engines.ml.evaluation.captioning import bleu
from backend.core.engines.ml.modalities.text.windows import MAX_LOG_LOSS, token_scores
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import first_output

MAX_DECODED = 256  # pairs decoded greedily for BLEU and exact match
EVAL_BATCH = 64


def score_pairs(
    model: Any,
    sources: Sequence[torch.Tensor],
    dec: torch.Tensor,
    labels: torch.Tensor,
    targets: list[str],
    codec: Any,
    spec: dict[str, Any],
    device: Any,
) -> dict[str, float]:
    """Teacher-forced loss, perplexity and token accuracy, then greedy BLEU and exact match (up to MAX_DECODED)."""
    total, count, correct = 0.0, 0, 0
    hypotheses: list[str] = []
    with torch.no_grad():
        for start in range(0, len(dec), EVAL_BATCH):
            *s, d, y = (t[start : start + EVAL_BATCH].to(device) for t in (*sources, dec, labels))
            t_sum, t_count, t_correct = token_scores(first_output(model(*s, d)), y)
            total, count, correct = total + float(t_sum), count + t_count, correct + t_correct
            if len(hypotheses) < MAX_DECODED:
                hypotheses += [codec.decode(ids) for ids in graph_runtime.greedy_decode(model, s, spec)]
    hypotheses = hypotheses[:MAX_DECODED]
    references = targets[: len(hypotheses)]
    loss = total / max(count, 1)
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, MAX_LOG_LOSS)),
        "token_accuracy": correct / max(count, 1),
        "bleu": bleu([[r] for r in references], hypotheses) if hypotheses else 0.0,
        "exact_match": sum(h.strip() == r.strip() for h, r in zip(hypotheses, references, strict=True))
        / max(len(hypotheses), 1),
    }
