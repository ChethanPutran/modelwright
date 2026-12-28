"""The text fidelity verifier (D25 §8.15): compares generated texts with a real dataset's texts by TF-IDF cosine
similarity (word and bigram vectors fitted on the real texts; no model download) and can drop copies.

Reported: how close each generated text is to its nearest real text (median, 95th percentile, share of near copies)
against the same figures for real texts held out of the comparison (a generator as good as the real data is no closer
than they are), length distributions, and how much of the generated vocabulary the real texts use.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from pydantic import Field

from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.verifiers.base import Verifier, VerifierSettings, VerifyResult

DEFAULT_REFERENCE_TEXTS = 10_000
MAX_REFERENCE_TEXTS = 50_000
HOLDOUT_SHARE = 0.1
MIN_HOLDOUT = 20
MAX_HOLDOUT = 1000
CHUNK = 500  # generated texts compared with the real ones at a time (a dense chunk x real block must stay small)
NEAR_COPY = 0.9
WHITESPACE = re.compile(r"\s+")
WORD = re.compile(r"\w+")


class TextFidelitySettings(VerifierSettings):
    dataset_id: str = Field(
        default="",
        description="A real dataset of this project with texts to compare with",
        json_schema_extra={"label": "Real dataset", "type": "select", "optionsFrom": "datasets"},
    )
    text_column: str = Field(
        default="text",
        min_length=1,
        description="The column of generated and real texts",
        json_schema_extra={"label": "Text column", "type": "text"},
    )
    drop_copies: bool = Field(
        default=True,
        description="Drop generated texts equal to a real text (ignoring case and spacing)",
        json_schema_extra={"label": "Drop copies of real texts", "type": "boolean"},
    )
    max_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Drop generated texts at least this similar to a real text; 0 keeps them",
        json_schema_extra={"label": "Drop texts at least this similar", "type": "number", "step": 0.05},
    )
    max_reference_texts: int = Field(
        default=DEFAULT_REFERENCE_TEXTS,
        ge=100,
        le=MAX_REFERENCE_TEXTS,
        description="Real texts used (a seeded sample when the dataset has more)",
        json_schema_extra={"label": "Real texts to compare", "type": "number", "advanced": True},
    )


def _normal(text: str) -> str:
    return WHITESPACE.sub(" ", text.strip().lower())


def _nearest(matrix: Any, real: Any, checkpoint: Any) -> np.ndarray:
    """Cosine similarity of each row of ``matrix`` to its nearest row of ``real`` (rows are L2-normalised)."""
    best = np.zeros(matrix.shape[0])
    transposed = real.T.tocsc()
    for start in range(0, matrix.shape[0], CHUNK):
        checkpoint()
        scores = (matrix[start : start + CHUNK] @ transposed).toarray()
        best[start : start + scores.shape[0]] = scores.max(axis=1) if scores.shape[1] else 0.0
    return np.clip(best, 0.0, 1.0)


def _spread(values: np.ndarray) -> dict[str, float]:
    return {
        "median": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "near_copies": round(float((values >= NEAR_COPY).mean()), 4),
    }


def _lengths(texts: list[str]) -> dict[str, float]:
    words = np.array([len(WORD.findall(t)) for t in texts], dtype=float)
    return {"mean_words": round(float(words.mean()), 2), "median_words": float(np.median(words))}


def check_text_fidelity(
    records: list[GeneratedRecord], s: TextFidelitySettings, ctx: GenerationContext
) -> VerifyResult:
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not s.dataset_id:
        raise GeneratorError("Choose the real dataset to compare with", "dataset_id")
    rows = ctx.reference_rows.get(s.dataset_id)
    if rows is None:
        raise GeneratorError(f"The rows of dataset {s.dataset_id!r} were not loaded for this run", "dataset_id")
    real = [t for row in rows if isinstance(t := row.get(s.text_column), str) and t.strip()]
    if not real:
        raise GeneratorError(f"The real dataset has no texts in column {s.text_column!r}", "text_column")
    rng = np.random.default_rng(ctx.seed)
    if len(real) > s.max_reference_texts:
        real = [real[int(i)] for i in sorted(rng.choice(len(real), size=s.max_reference_texts, replace=False))]
    seen = {_normal(t) for t in real}
    texts = [(r, r.fields.get(s.text_column)) for r in records]
    copies = sum(1 for _, t in texts if isinstance(t, str) and _normal(t) in seen)
    candidates = [(r, t) for r, t in texts if isinstance(t, str) and t.strip()]
    metrics: dict[str, Any] = {"dataset_id": s.dataset_id, "copies": copies, "real_texts": len(real)}
    if len(real) < MIN_HOLDOUT * 2 or not candidates:
        metrics["note"] = "Too few real or generated texts to compare."
        remaining = [r for r, t in texts if not (s.drop_copies and isinstance(t, str) and _normal(t) in seen)]
        return VerifyResult(remaining, {"copy_of_real": copies} if copies and s.drop_copies else {}, metrics)

    holdout_size = min(MAX_HOLDOUT, max(MIN_HOLDOUT, int(len(real) * HOLDOUT_SHARE)))
    order = rng.permutation(len(real))
    held = [real[int(i)] for i in order[:holdout_size]]
    base = [real[int(i)] for i in order[holdout_size:]]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=50_000)
    base_matrix = vectorizer.fit_transform(base)
    generated_matrix = vectorizer.transform([t for _, t in candidates])
    ctx.checkpoint()
    similarity = _nearest(generated_matrix, base_matrix, ctx.checkpoint)
    held_similarity = _nearest(vectorizer.transform(held), base_matrix, ctx.checkpoint)

    generated_words = {w.lower() for _, t in candidates for w in WORD.findall(t)}
    real_words = {w.lower() for t in real for w in WORD.findall(t)}
    metrics |= {
        "generated": _spread(similarity),
        "real_held_out": _spread(held_similarity),
        "lengths": {"generated": _lengths([t for _, t in candidates]), "real": _lengths(real)},
        "vocabulary_in_real": round(len(generated_words & real_words) / max(len(generated_words), 1), 4),
    }
    too_close = {
        id(r)
        for (r, _), value in zip(candidates, similarity, strict=True)
        if s.max_similarity and value >= s.max_similarity
    }
    kept: list[GeneratedRecord] = []
    dropped = {"copy_of_real": 0, "too_similar_to_real": 0}
    for record, text in texts:
        if s.drop_copies and isinstance(text, str) and _normal(text) in seen:
            dropped["copy_of_real"] += 1
        elif id(record) in too_close:
            dropped["too_similar_to_real"] += 1
        else:
            kept.append(record)
    return VerifyResult(kept, {k: v for k, v in dropped.items() if v}, metrics)


TEXT_FIDELITY_VERIFIERS = [
    Verifier(
        id="text_fidelity",
        name="Fidelity to real texts",
        description="Compares the texts with a real dataset's texts (TF-IDF similarity to the nearest real text, "
        "length, vocabulary) and drops copies.",
        modalities=frozenset({"text"}),
        settings=TextFidelitySettings,
        check=check_text_fidelity,
        reference="rows",
    ),
]
