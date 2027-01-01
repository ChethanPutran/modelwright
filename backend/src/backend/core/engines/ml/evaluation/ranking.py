"""Ranking metrics through ``pytrec_eval`` (TREC's reference scorer), and average precision over classes through
scikit-learn.

Each query has a ranked list of item ids (best first) and its relevant items, either a list (all equally relevant) or a
mapping of item to a whole-number gain (NDCG uses the gains; the others count a gain above 0 as relevant). Queries
without a relevant item are left out. Every score is the mean over queries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _gains(relevant: Sequence[str] | Mapping[str, float]) -> dict[str, int]:
    if not isinstance(relevant, Mapping):
        return dict.fromkeys((str(item) for item in relevant), 1)
    if any(float(gain) != int(float(gain)) for gain in relevant.values()):
        raise ValueError("Relevance gains must be whole numbers")
    return {str(item): int(float(gain)) for item, gain in relevant.items() if float(gain) > 0}


def ranking_metrics(
    ranked: Sequence[Sequence[str]], relevant: Sequence[Sequence[str] | Mapping[str, float]], k: int = 10
) -> dict[str, float]:
    """``mrr``, ``map`` (over the whole list), and ``ndcg_at_k``, ``recall_at_k``, ``precision_at_k``."""
    import pytrec_eval

    if len(ranked) != len(relevant):
        raise ValueError("Each ranked list needs its relevant items")
    names = {
        "mrr": "recip_rank",
        "map": "map",
        "ndcg_at_k": f"ndcg_cut_{k}",
        "recall_at_k": f"recall_{k}",
        "precision_at_k": f"P_{k}",
    }
    wanted = {str(q): gains for q, items in enumerate(relevant) if (gains := _gains(items))}
    run: dict[str, dict[str, float]] = {}
    for q in wanted:
        items = list(dict.fromkeys(str(item) for item in ranked[int(q)]))  # listed twice counts at its first place
        run[q] = {item: float(len(items) - place) for place, item in enumerate(items)}
    measures = {"recip_rank", "map", f"ndcg_cut.{k}", f"recall.{k}", f"P.{k}"}
    scored = pytrec_eval.RelevanceEvaluator(wanted, measures).evaluate(run)
    return {name: sum(row[theirs] for row in scored.values()) / max(len(wanted), 1) for name, theirs in names.items()}


def average_precision(scores: np.ndarray, targets: np.ndarray) -> float:
    """Mean over classes of the average precision of ranking every sample by that class's score (classes with no
    sample are left out). ``scores`` is ``[N, classes]``, ``targets`` the ``N`` true class numbers."""
    from sklearn.metrics import average_precision_score

    found = [
        float(average_precision_score(targets == c, scores[:, c]))
        for c in range(scores.shape[1])
        if (targets == c).any()
    ]
    return float(np.mean(found)) if found else 0.0
