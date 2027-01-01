"""Scoring an encoder-decoder graph on its sources and their target texts: the seq2seq program's validation and the evaluation
stage use the same function (C2, C3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from backend.core.engines.ml.evaluation.captioning import bleu
from backend.core.engines.ml.evaluation.rouge import rouge
from backend.core.engines.ml.modalities.text.windows import MAX_LOG_LOSS, token_scores
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.graph_runtime import first_output

MAX_DECODED = 256  # pairs decoded greedily for BLEU and exact match
EVAL_BATCH = 64


def ctc_loss(logits: torch.Tensor, labels: torch.Tensor, blank: int) -> torch.Tensor:
    """The summed negative log-likelihood of the label rows (padded with ``IGNORE_LABEL``) under every way to spread
    them over the moments of ``logits`` ``[B, T, V]``."""
    kept = labels != graph_runtime.IGNORE_LABEL
    steps = torch.full((len(logits),), logits.shape[1], dtype=torch.long)
    log_probs = logits.float().log_softmax(-1).transpose(0, 1)
    return torch.nn.functional.ctc_loss(
        log_probs, labels[kept], steps, kept.sum(1).cpu(), blank=blank, reduction="sum", zero_infinity=True
    )


def error_rate(references: Sequence[Sequence[str]], hypotheses: Sequence[Sequence[str]]) -> float:
    """Insertions, deletions and swaps that turn the hypotheses into the references, per item of the references."""
    return sum(map(_edits, references, hypotheses)) / max(1, sum(len(r) for r in references))


def _edits(a: Sequence[str], b: Sequence[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1]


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
    """Teacher-forced loss, perplexity and token accuracy, then greedy BLEU and exact match (up to MAX_DECODED). Models
    that hear a recording also get the word and character error rate; a CTC model has a loss per token but no perplexity
    or token accuracy, for it never sees the target."""
    ctc = spec.get("decoding") == graph_runtime.CTC
    total, count, correct = 0.0, 0, 0
    hypotheses: list[str] = []
    with torch.no_grad():
        for start in range(0, len(dec), EVAL_BATCH):
            *s, d, y = (t[start : start + EVAL_BATCH].to(device) for t in (*sources, dec, labels))
            if ctc:
                total += float(ctc_loss(first_output(model(*s)), y, int(spec["blank_id"])))
                count += int((y != graph_runtime.IGNORE_LABEL).sum())
            else:
                t_sum, t_count, t_correct = token_scores(first_output(model(*s, d)), y)
                total, count, correct = total + float(t_sum), count + t_count, correct + t_correct
            if len(hypotheses) < MAX_DECODED:
                hypotheses += [codec.decode(ids) for ids in graph_runtime.greedy_decode(model, s, spec)]
    hypotheses = hypotheses[:MAX_DECODED]
    references = targets[: len(hypotheses)]
    loss = total / max(count, 1)
    scores = {"loss": loss}
    if not ctc:
        scores |= {"perplexity": math.exp(min(loss, MAX_LOG_LOSS)), "token_accuracy": correct / max(count, 1)}
    if any(i["encoding"] == graph_runtime.SOUND for i in graph_runtime.source_inputs(spec)):
        scores["wer"] = error_rate([r.split() for r in references], [h.split() for h in hypotheses])
        scores["cer"] = error_rate([r.strip() for r in references], [h.strip() for h in hypotheses])
    return scores | rouge([[r] for r in references], hypotheses) | {
        "bleu": bleu([[r] for r in references], hypotheses) if hypotheses else 0.0,
        "exact_match": sum(h.strip() == r.strip() for h, r in zip(hypotheses, references, strict=True))
        / max(len(hypotheses), 1),
    }
