"""Verifiers for generated text (D25 §6, phase 2): model refusals and boilerplate, near-duplicates (MinHash over word
shingles, banded so only likely pairs are compared) and decontamination against an evaluation dataset (word n-gram
overlap). The language check needs fastText and comes with the ``modelwright-web-text`` plugin."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
from pydantic import Field

from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.verifiers.base import Verifier, VerifierSettings, VerifyResult

TEXT = frozenset({"text"})
WORD = re.compile(r"\w+", re.UNICODE)
PRIME = (1 << 31) - 1  # hashes and coefficients stay under 2**31, so a*x + b fits in uint64
PERMUTATIONS = 64
BANDS = 16  # 16 bands of 4 rows: pairs above about 0.6 Jaccard almost always share a band
DEFAULT_COLUMNS = ["text", "prompt", "response"]
REFUSAL_PHRASES = [
    "as an ai",
    "as a language model",
    "i'm sorry, but",
    "i am sorry, but",
    "i cannot help",
    "i can't help",
    "i cannot assist",
    "i can't assist",
    "i'm unable to",
    "i am unable to",
    "here are some examples",
]


def _texts(record: GeneratedRecord, columns: list[str]) -> list[str]:
    return [v for c in columns if isinstance(v := record.fields.get(c), str)]


def _columns_field(label: str = "Text columns") -> Any:
    return Field(
        default_factory=lambda: list(DEFAULT_COLUMNS),
        min_length=1,
        description="Columns to check (those a row lacks are skipped)",
        json_schema_extra={"label": label, "type": "tags"},
    )


class RefusalSettings(VerifierSettings):
    columns: list[str] = _columns_field()
    phrases: list[str] = Field(
        default_factory=lambda: list(REFUSAL_PHRASES),
        max_length=200,
        description="A row whose text contains one of these (any case) is dropped",
        json_schema_extra={"label": "Phrases", "type": "tags"},
    )


def check_refusal(records: list[GeneratedRecord], s: RefusalSettings, ctx: GenerationContext) -> VerifyResult:
    phrases = [p.lower() for p in s.phrases if p.strip()]
    kept = []
    for index, record in enumerate(records):
        if index % 1000 == 0:
            ctx.checkpoint()
        if any(p in text.lower() for text in _texts(record, s.columns) for p in phrases):
            continue
        kept.append(record)
    dropped = len(records) - len(kept)
    return VerifyResult(kept, {"refusal_or_boilerplate": dropped} if dropped else {})


class NearDuplicateSettings(VerifierSettings):
    columns: list[str] = _columns_field()
    threshold: float = Field(
        default=0.8,
        ge=0.5,
        le=1.0,
        description="Word-shingle Jaccard similarity at or above which a later row is dropped",
        json_schema_extra={"label": "Similarity", "type": "probability"},
    )
    shingle: int = Field(default=3, ge=1, le=10, json_schema_extra={"label": "Words per shingle", "type": "number"})


def _shingles(text: str, size: int) -> set[int]:
    words = [w.lower() for w in WORD.findall(text)]
    grams = [" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))] if words else []
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") % PRIME for g in grams}


def _signature(shingles: set[int], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    values = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    signature: np.ndarray = ((np.outer(a, values) + b[:, None]) % PRIME).min(axis=1)
    return signature


def check_near_duplicates(
    records: list[GeneratedRecord], s: NearDuplicateSettings, ctx: GenerationContext
) -> VerifyResult:
    rng = np.random.default_rng(0)  # fixed: the same rows always give the same signatures
    a = rng.integers(1, PRIME, PERMUTATIONS).astype(np.uint64)
    b = rng.integers(0, PRIME, PERMUTATIONS).astype(np.uint64)
    rows_per_band = PERMUTATIONS // BANDS
    buckets: dict[tuple[int, bytes], list[int]] = {}
    kept_shingles: list[set[int]] = []
    kept: list[GeneratedRecord] = []
    for index, record in enumerate(records):
        if index % 500 == 0:
            ctx.checkpoint()
        shingles: set[int] = set()
        for text in _texts(record, s.columns):
            shingles |= _shingles(text, s.shingle)
        if not shingles:
            kept.append(record)
            kept_shingles.append(shingles)
            continue
        signature = _signature(shingles, a, b)
        bands = [
            (band, signature[band * rows_per_band : (band + 1) * rows_per_band].tobytes()) for band in range(BANDS)
        ]
        candidates = {j for key in bands for j in buckets.get(key, [])}
        if any(len(shingles & kept_shingles[j]) / len(shingles | kept_shingles[j]) >= s.threshold for j in candidates):
            continue
        position = len(kept)
        kept.append(record)
        kept_shingles.append(shingles)
        for key in bands:
            buckets.setdefault(key, []).append(position)
    dropped = len(records) - len(kept)
    return VerifyResult(kept, {"near_duplicate": dropped} if dropped else {})


class DecontaminationSettings(VerifierSettings):
    dataset_id: str = Field(
        default="",
        description="An evaluation or test dataset of this project; rows overlapping it are dropped",
        json_schema_extra={"label": "Evaluation dataset", "type": "select", "optionsFrom": "datasets"},
    )
    reference_column: str = Field(
        default="text", min_length=1, json_schema_extra={"label": "Its text column", "type": "text"}
    )
    columns: list[str] = _columns_field("Generated text columns")
    ngram: int = Field(
        default=8,
        ge=3,
        le=50,
        description="A row sharing any run of this many words with the dataset is dropped",
        json_schema_extra={"label": "Words in a match", "type": "number"},
    )


def _ngrams(text: str, n: int) -> set[str]:
    words = [w.lower() for w in WORD.findall(text)]
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_decontamination(
    records: list[GeneratedRecord], s: DecontaminationSettings, ctx: GenerationContext
) -> VerifyResult:
    if not s.dataset_id:
        raise GeneratorError("Choose the evaluation dataset to check against", "dataset_id")
    reference = ctx.references.get((s.dataset_id, s.reference_column))
    if reference is None:
        raise GeneratorError(f"The texts of dataset {s.dataset_id!r} were not loaded for this run", "dataset_id")
    seen: set[str] = set()
    for index, text in enumerate(reference):
        if index % 5000 == 0:
            ctx.checkpoint()
        seen |= _ngrams(text, s.ngram)
    kept = []
    for index, record in enumerate(records):
        if index % 1000 == 0:
            ctx.checkpoint()
        if any(_ngrams(text, s.ngram) & seen for text in _texts(record, s.columns)):
            continue
        kept.append(record)
    dropped = len(records) - len(kept)
    metrics = {"reference_rows": len(reference), "reference_ngrams": len(seen)}
    return VerifyResult(kept, {"overlaps_eval_set": dropped} if dropped else {}, metrics)


TEXT_VERIFIERS = [
    Verifier(
        id="refusal",
        name="Refusals and boilerplate",
        description="Drops texts with refusal or meta phrases such as 'As an AI' or 'Here are some examples'.",
        modalities=TEXT,
        settings=RefusalSettings,
        check=check_refusal,
        default_for=TEXT,
    ),
    Verifier(
        id="near_dedup",
        name="Near-duplicates",
        description="Drops texts too similar to an earlier one (MinHash over word shingles).",
        modalities=TEXT,
        settings=NearDuplicateSettings,
        check=check_near_duplicates,
        default_for=TEXT,
    ),
    Verifier(
        id="decontaminate",
        name="Decontamination",
        description="Drops texts that share a run of words with an evaluation dataset, so tests stay fair.",
        modalities=TEXT,
        settings=DecontaminationSettings,
        check=check_decontamination,
        reference="texts",
    ),
]
