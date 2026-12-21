"""Train/test leakage detection without models: exact and near-duplicate overlap, and shared groups.

- **Exact**: the same normalised text (case, punctuation and spacing ignored), or the same image bytes.
- **Near, text**: Jaccard similarity of word 3-gram shingles, found through an inverted index of shingle hashes so
  only records sharing a shingle are compared.
- **Near, images**: a 64-bit difference hash (dHash, 9x8 greyscale) and Hamming distance <= ``HAMMING_MAX``; five
  chunks of the hash are indexed (a pair within 4 bits differs in at most 4 chunks, so one chunk matches).
- **Groups**: a group value (patient, subject, ...) present in both sets, for metadata that names one.

``leakage_check`` shapes the result as the Evaluation report's ``LeakageCheck`` (status, method, duplicates) with the
counts and a few examples. Nothing here reads a model or the network.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SHINGLE_WORDS = 3
JACCARD_MIN = 0.8
HAMMING_MAX = 4
HASH_BITS, HASH_CHUNKS = 64, 5
MAX_EXAMPLES = 5
GROUP_COLUMNS = ("group", "group_id", "patient", "patient_id", "subject", "subject_id", "user_id", "session_id")
_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)


LEAKAGE_NO_TRAIN = {
    "status": "not_run",
    "method": "no training images to compare with: the whole training folder was evaluated, or the model's folder is gone",
    "duplicates": 0,
}


def normalise_text(text: str) -> str:
    """Lower case, punctuation removed, whitespace collapsed."""
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def shingles(text: str, size: int = SHINGLE_WORDS) -> set[int]:
    """Hashes of the word ``size``-grams of ``text`` (the whole text is one shingle when shorter)."""
    words = normalise_text(text).split()
    grams = [" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))] if words else []
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams}


def text_overlap(train: Sequence[str], test: Sequence[str], threshold: float = JACCARD_MIN) -> dict[str, Any]:
    """Test texts equal (``exact``) or similar (``near``, Jaccard >= threshold) to a training text; the test indices
    of each are listed."""
    exact_keys = {normalise_text(t) for t in train if t.strip()}
    index: dict[int, list[int]] = defaultdict(list)
    train_sets = [shingles(t) for t in train]
    for i, grams in enumerate(train_sets):
        for g in grams:
            index[g].append(i)
    exact: list[int] = []
    near: list[int] = []
    for j, text in enumerate(test):
        if not text.strip():
            continue
        if normalise_text(text) in exact_keys:
            exact.append(j)
            continue
        grams = shingles(text)
        seen: dict[int, int] = defaultdict(int)
        for g in grams:
            for i in index.get(g, ()):
                seen[i] += 1
        for i, shared in seen.items():
            union = len(grams) + len(train_sets[i]) - shared
            if union and shared / union >= threshold:
                near.append(j)
                break
    return {"exact": exact, "near": near}


def dhash(path: Path) -> int | None:
    """64-bit difference hash of an image file; None when it cannot be read."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as img:
            pixels = list(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    except (OSError, UnidentifiedImageError) as exc:
        logger.info("No perceptual hash for %s: %s", path.name, exc)
        return None
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return bits


def _chunks(value: int) -> list[tuple[int, int]]:
    width = HASH_BITS // HASH_CHUNKS + 1
    return [(k, (value >> (k * width)) & ((1 << width) - 1)) for k in range(HASH_CHUNKS)]


def hash_overlap(
    train: Sequence[int | None], test: Sequence[int | None], max_distance: int = HAMMING_MAX
) -> dict[str, Any]:
    """Test hashes identical (``exact``) or within ``max_distance`` bits (``near``) of a training hash."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    exact_set = {h for h in train if h is not None}
    for i, h in enumerate(train):
        if h is not None:
            for key in _chunks(h):
                buckets[key].append(i)
    exact: list[int] = []
    near: list[int] = []
    for j, h in enumerate(test):
        if h is None:
            continue
        if h in exact_set:
            exact.append(j)
            continue
        candidates = {i for key in _chunks(h) for i in buckets.get(key, ())}
        if any(train[i] is not None and (h ^ int(train[i] or 0)).bit_count() <= max_distance for i in candidates):
            near.append(j)
    return {"exact": exact, "near": near}


def group_overlap(train: Sequence[Hashable | None], test: Sequence[Hashable | None]) -> list[Hashable]:
    """Group values that occur in both sets (empty values are ignored), sorted by their text."""
    shared = {g for g in train if g not in (None, "")} & {g for g in test if g not in (None, "")}
    return sorted(shared, key=str)


def group_column(columns: Sequence[str]) -> str | None:
    """The first column of ``columns`` that names a group (patient, subject, ...)."""
    lowered = {c.lower(): c for c in columns}
    return next((lowered[g] for g in GROUP_COLUMNS if g in lowered), None)


def leakage_check(
    method: str,
    overlap: dict[str, Any] | None,
    shared_groups: Sequence[Hashable] = (),
    test_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The report's ``leakage_check``: ``failed`` when test samples have an exact or near twin in training (or a
    group is shared), ``passed`` otherwise; ``duplicates`` counts those test samples."""
    exact = list((overlap or {}).get("exact", []))
    near = list((overlap or {}).get("near", []))
    ids = test_ids or []

    def name(i: int) -> str:
        return ids[i] if i < len(ids) else str(i)

    return {
        "status": "failed" if exact or near or shared_groups else "passed",
        "method": method + (f"; shared {GROUP_COLUMNS[0]} values" if shared_groups else ""),
        "duplicates": len(exact) + len(near),
        "exact": len(exact),
        "near": len(near),
        "shared_groups": len(shared_groups),
        "examples": [name(i) for i in (exact + near)[:MAX_EXAMPLES]],
    }
