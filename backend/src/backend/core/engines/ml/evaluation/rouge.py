"""ROUGE (Lin, 2004) through Google's ``rouge-score``: how much of the reference text the generated text holds.

ROUGE-1 and ROUGE-2 count shared words and word pairs, ROUGE-L the longest common subsequence of words. Each is the
F-measure against the best matching reference, averaged over the examples, in [0, 1]. Words are not stemmed.
"""

from __future__ import annotations

from collections.abc import Sequence

LIBRARY_NAMES = {"rouge1": "rouge1", "rouge2": "rouge2", "rouge_l": "rougeL"}  # ours -> the library's


def rouge(references: Sequence[Sequence[str]], hypotheses: Sequence[str]) -> dict[str, float]:
    """``rouge1``, ``rouge2`` and ``rouge_l`` of each hypothesis against its references, averaged."""
    from rouge_score.rouge_scorer import RougeScorer

    if len(references) != len(hypotheses):
        raise ValueError("Each hypothesis needs its list of references")
    scorer = RougeScorer(list(LIBRARY_NAMES.values()), use_stemmer=False)
    rows = [
        scorer.score_multi(refs, hypothesis)
        for group, hypothesis in zip(references, hypotheses, strict=True)
        if (refs := [r for r in group if r.strip()])
    ]
    return {
        name: sum(row[theirs].fmeasure for row in rows) / max(len(rows), 1) for name, theirs in LIBRARY_NAMES.items()
    }
