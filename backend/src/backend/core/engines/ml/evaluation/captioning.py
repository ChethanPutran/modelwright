"""Caption metrics in plain Python (no extra dependency): BLEU-4 and CIDEr.

Both compare a generated caption with several reference captions of the same image. Text is lower-cased and split on
anything that is not a letter or digit, so the scores do not depend on punctuation. They are corpus-level numbers in
[0, 1] (BLEU) and roughly [0, 10] (CIDEr, as in the original paper: the cosine similarity of TF-IDF weighted n-gram
vectors for n = 1..4, averaged, with a Gaussian length penalty, times 10).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+")
MAX_N = 4
CIDER_SIGMA = 6.0
CIDER_SCALE = 10.0


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _ngrams(words: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def bleu(references: Sequence[Sequence[str]], hypotheses: Sequence[str], max_n: int = MAX_N) -> float:
    """Corpus BLEU (Papineni et al.): the geometric mean of the clipped n-gram precisions for n = 1..``max_n`` times the
    brevity penalty, where the reference length is the one closest to the hypothesis. 0 when any precision is 0."""
    if len(references) != len(hypotheses):
        raise ValueError("Each hypothesis needs its list of references")
    matched, total = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for refs, hyp in zip(references, hypotheses, strict=True):
        words = tokens(hyp)
        ref_words = [tokens(r) for r in refs if tokens(r)]
        if not ref_words:
            continue
        hyp_len += len(words)
        ref_len += min((len(r) for r in ref_words), key=lambda n: (abs(n - len(words)), n))
        for n in range(1, max_n + 1):
            own = _ngrams(words, n)
            best: Counter[tuple[str, ...]] = Counter()
            for r in ref_words:
                for gram, count in _ngrams(r, n).items():
                    best[gram] = max(best[gram], count)
            matched[n - 1] += sum(min(c, best[g]) for g, c in own.items())
            total[n - 1] += sum(own.values())
    if not hyp_len or not all(matched[i] and total[i] for i in range(max_n)):
        return 0.0
    precision = sum(math.log(matched[i] / total[i]) for i in range(max_n)) / max_n
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return float(brevity * math.exp(precision))


def cider(references: Sequence[Sequence[str]], hypotheses: Sequence[str]) -> float:
    """CIDEr (Vedantam et al.): the mean over images of the n-gram TF-IDF cosine similarity between the hypothesis and each
    reference (n = 1..4, averaged), damped by a Gaussian of the length difference, times 10. The inverse document
    frequency counts the images whose references contain an n-gram, so words every caption uses weigh little."""
    if len(references) != len(hypotheses):
        raise ValueError("Each hypothesis needs its list of references")
    refs = [[tokens(r) for r in group if tokens(r)] for group in references]
    document_frequency: Counter[tuple[str, ...]] = Counter()
    for group in refs:
        for gram in {g for r in group for n in range(1, MAX_N + 1) for g in _ngrams(r, n)}:
            document_frequency[gram] += 1
    images = max(1, len(refs))

    def vector(words: Sequence[str], n: int) -> tuple[dict[tuple[str, ...], float], float]:
        counts = _ngrams(words, n)
        weights = {g: c * math.log(images / max(1.0, float(document_frequency.get(g, 0)))) for g, c in counts.items()}
        return weights, math.sqrt(sum(w * w for w in weights.values()))

    def similarity(hyp: Sequence[str], ref: Sequence[str], n: int) -> float:
        h, h_norm = vector(hyp, n)
        r, r_norm = vector(ref, n)
        if not h_norm or not r_norm:
            return 0.0
        clipped = sum(min(w, r[g]) * r[g] for g, w in h.items() if g in r)  # CIDEr-D: clip, so repeats do not pay
        penalty = math.exp(-((len(hyp) - len(ref)) ** 2) / (2 * CIDER_SIGMA**2))
        return clipped / (h_norm * r_norm) * penalty

    scores = []
    for group, hypothesis in zip(refs, hypotheses, strict=True):
        if not group:
            continue
        words = tokens(hypothesis)
        per_n = [sum(similarity(words, r, n) for r in group) / len(group) for n in range(1, MAX_N + 1)]
        scores.append(sum(per_n) / MAX_N * CIDER_SCALE)
    return float(sum(scores) / len(scores)) if scores else 0.0
