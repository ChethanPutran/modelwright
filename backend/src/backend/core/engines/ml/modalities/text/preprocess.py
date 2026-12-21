"""
Turn collected documents into a training-ready text dataset:

1. clean      unicode normalisation, control chars, URLs/emails (optional),
              boilerplate lines, whitespace; case and punctuation are kept
              (language models learn from them) unless asked otherwise
2. filter     min / max document length, language check (ASCII-letter ratio
              for "en"), exact and near-duplicate removal (word shingles)
3. enrich     keywords and capitalised-phrase entities in metadata (optional)
4. chunk      split long documents into overlapping word windows
5. split      train / validation / test, by document so chunks of one document
              never land in both

Output: a directory with train.jsonl, validation.jsonl, test.jsonl (when test_split > 0) and stats.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.runtime.records import SPLIT_FILES, load_records, write_jsonl

from .corpus import text_of

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CONTROL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​-‏﻿]")
CITATION_RE = re.compile(r"\[(?:\d+|citation needed|edit)\]", re.I)
BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(see also|references|external links|further reading|notes|bibliography|"
    r"cookie|accept all|subscribe|sign in|log in|all rights reserved|privacy policy)\b",
    re.I,
)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|and|de|van|von)\s+|\s+)){1,3}[A-Z][a-z]+\b")
STOPWORDS = set(
    """a an and are as at be been but by for from had has have he her his i if in into is it its
of on or our she so such than that the their them then there these they this those to was we were
what when where which while who will with would you your not no can could do does did may might
also more most other some any each many much one two over very about after before between""".split()
)


MAX_HELD_OUT = 0.9  # validation_split + test_split must stay below this
SHORT_LINE_CHARS = 25  # "advanced" cleaning drops lines shorter than this without end punctuation
MIN_ASCII_LETTER_RATIO = 0.8  # share of ASCII letters for a text to count as English
MIN_KEYWORD_CHARS = 3  # keywords must be longer than this

@dataclass
class PreprocessOptions:
    clean_method: str = "standard"  # standard | advanced (also drops boilerplate lines)
    lowercase: bool = False
    remove_urls: bool = True
    remove_stopwords: bool = False  # hurts language modelling; off by default
    normalize_text: bool = True
    min_doc_length: int = 50  # characters
    max_doc_length: int = 100_000  # characters (longer documents are truncated)
    language: str = "en"
    dedup_threshold: float = 0.9  # Jaccard similarity of word 5-shingles
    extract_keywords: bool = True
    extract_entities: bool = True
    chunk_size_words: int = 200
    chunk_overlap_words: int = 20
    validation_split: float = 0.1
    test_split: float = 0.0  # held out for evaluation only; training never reads it
    seed: int = 42
    text_field: str | None = None


@dataclass
class PreprocessStats:
    input_documents: int = 0
    empty: int = 0
    too_short: int = 0
    wrong_language: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    kept_documents: int = 0
    truncated: int = 0
    train_chunks: int = 0
    validation_chunks: int = 0
    test_chunks: int = 0
    input_characters: int = 0
    output_characters: int = 0
    sources: dict[str, int] = field(default_factory=dict)


def clean_text(text: str, opts: PreprocessOptions) -> str:
    if opts.normalize_text:
        text = unicodedata.normalize("NFKC", text)
    text = CONTROL_RE.sub("", text)
    text = CITATION_RE.sub("", text)
    if opts.remove_urls:
        text = URL_RE.sub("", text)
        text = EMAIL_RE.sub("", text)
    lines: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if opts.clean_method == "advanced":
            if BOILERPLATE_LINE_RE.match(line) or (len(line) < SHORT_LINE_CHARS and not line.endswith((".", "!", "?", ":"))):
                continue
        lines.append(line)
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if opts.lowercase:
        text = text.lower()
    if opts.remove_stopwords:
        text = " ".join(w for w in text.split(" ") if w.lower() not in STOPWORDS)
    return text


def looks_like_language(text: str, language: str) -> bool:
    if language not in ("en", "english"):
        return True  # no detector for other languages; keep everything
    letters = [c for c in text[:5000] if c.isalpha()]
    if not letters:
        return False
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    return ascii_ratio > MIN_ASCII_LETTER_RATIO


def _shingles(text: str, n: int = 5) -> set[int]:
    words = WORD_RE.findall(text.lower())
    if len(words) < n:
        return {hash(" ".join(words))}
    return {hash(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


def _minhash(shingles: set[int], seeds: list[int]) -> tuple[int, ...]:
    return tuple(min((s ^ seed) & 0xFFFFFFFF for s in shingles) for seed in seeds)


class NearDuplicateFilter:
    """MinHash + LSH banding; candidates are confirmed with exact Jaccard."""

    def __init__(self, threshold: float, num_perm: int = 64, bands: int = 16) -> None:
        self.threshold = threshold
        rng = random.Random(1234)
        self.seeds = [rng.getrandbits(32) for _ in range(num_perm)]
        self.bands = bands
        self.rows = num_perm // bands
        self.buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        self.kept: list[set[int]] = []

    def is_duplicate(self, text: str) -> bool:
        sh = _shingles(text)
        sig = _minhash(sh, self.seeds)
        keys = [(b, sig[b * self.rows : (b + 1) * self.rows]) for b in range(self.bands)]
        candidates = {i for k in keys for i in self.buckets.get(k, [])}
        for i in candidates:
            other = self.kept[i]
            inter = len(sh & other)
            if inter and inter / len(sh | other) >= self.threshold:
                return True
        idx = len(self.kept)
        self.kept.append(sh)
        for k in keys:
            self.buckets.setdefault(k, []).append(idx)
        return False


def keywords(text: str, k: int = 8) -> list[str]:
    counts = Counter(w.lower() for w in WORD_RE.findall(text) if len(w) > MIN_KEYWORD_CHARS and w.lower() not in STOPWORDS)
    return [w for w, _ in counts.most_common(k)]


def entities(text: str, k: int = 10) -> list[str]:
    counts = Counter(m.group(0) for m in ENTITY_RE.finditer(text[:20000]))
    return [e for e, _ in counts.most_common(k)]


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split into windows of ~`size` words overlapping by `overlap`; keeps paragraph breaks."""
    tokens = re.findall(r"\S+|\n\n", text)
    words = [t for t in tokens]
    n_words = sum(t != "\n\n" for t in words)
    if size <= 0 or n_words <= size:
        return [text]
    step = max(1, size - max(0, min(overlap, size - 1)))
    # positions of real words in `tokens`
    word_pos = [i for i, t in enumerate(tokens) if t != "\n\n"]
    chunks: list[str] = []
    for start in range(0, n_words, step):
        end = min(n_words, start + size)
        piece = tokens[word_pos[start] : word_pos[end - 1] + 1]
        chunk = " ".join(piece).replace(" \n\n ", "\n\n").strip()
        if end - start < size // 4 and chunks:
            break  # tail already covered by the previous window's overlap
        chunks.append(chunk)
        if end == n_words:
            break
    return chunks


@dataclass(frozen=True)
class Screened:
    """One record after cleaning and the per-document filters; ``rejected`` names the ``PreprocessStats`` counter."""

    text: str
    input_characters: int
    truncated: bool = False
    rejected: str | None = None  # "empty" | "too_short" | "wrong_language"


def screen(record: dict[str, Any], opts: PreprocessOptions) -> Screened:
    """Clean one record and apply the length and language filters (the per-document part of ``preprocess``)."""
    raw = text_of(record, opts.text_field)
    if not raw.strip():
        return Screened("", len(raw), rejected="empty")
    text = clean_text(raw, opts)
    if len(text) < opts.min_doc_length:
        return Screened(text, len(raw), rejected="too_short")
    truncated = len(text) > opts.max_doc_length
    if truncated:
        text = text[: opts.max_doc_length].rsplit(" ", 1)[0]
    if not looks_like_language(text, opts.language):
        return Screened(text, len(raw), truncated, rejected="wrong_language")
    return Screened(text, len(raw), truncated)


def content_digest(text: str) -> str:
    """The exact-duplicate key: the text without case, punctuation and spaces."""
    return hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()


def document(record: dict[str, Any], text: str, digest: str, opts: PreprocessOptions) -> dict[str, Any]:
    """The output document of a kept record, with keywords and entities when asked for."""
    metadata = record.get("metadata")
    meta: dict[str, Any] = metadata if isinstance(metadata, dict) else {}
    doc = {
        "id": str(record.get("id") or digest[:16]),
        "title": meta.get("title") or record.get("title"),
        "source": record.get("source") or meta.get("scraper"),
        "url": meta.get("url") or record.get("url"),
        "content": text,
    }
    if opts.extract_keywords:
        doc["keywords"] = keywords(text)
    if opts.extract_entities:
        doc["entities"] = entities(text)
    return doc


def nothing_kept(stats: PreprocessStats) -> str:
    return (
        f"All {stats.input_documents} documents were filtered out "
        f"(too short: {stats.too_short}, duplicates: {stats.exact_duplicates + stats.near_duplicates}, "
        f"other language: {stats.wrong_language}). Lower min_doc_length or collect more data."
    )


def check_held_out(opts: PreprocessOptions) -> None:
    if opts.validation_split + opts.test_split >= MAX_HELD_OUT:
        raise ValueError(
            f"validation_split + test_split is {opts.validation_split + opts.test_split:g}; keep it below "
            f"{MAX_HELD_OUT} so there is data left to train on"
        )


def held_out_counts(kept: int, opts: PreprocessOptions) -> dict[str, int]:
    """How many of ``kept`` documents go to validation and test; at least one document is left to train on."""
    held = {"validation": opts.validation_split, "test": opts.test_split}
    counts = {name: max(1, round(kept * frac)) if frac > 0 else 0 for name, frac in held.items()}
    while counts["validation"] + counts["test"] > kept - 1 and any(counts.values()):  # keep one training doc
        name = "test" if counts["test"] >= counts["validation"] else "validation"
        counts[name] -= 1
    return counts


def chunk_rows(doc: dict[str, Any], opts: PreprocessOptions) -> list[dict[str, Any]]:
    """The output rows of one document: its chunks, each with the document's fields."""
    return [
        {**doc, "content": chunk, "chunk": c, "doc_id": doc["id"], "id": f"{doc['id']}-{c}"}
        for c, chunk in enumerate(chunk_words(doc["content"], opts.chunk_size_words, opts.chunk_overlap_words))
    ]


def preprocess(
    input_path: str, output_dir: Path, opts: PreprocessOptions, report: Callable[[float, str], None] | None = None
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    stats = PreprocessStats()
    report(5, f"Loading documents from {input_path}")
    records = load_records(input_path)
    stats.input_documents = len(records)
    if not records:
        raise ValueError(f"No documents found in {input_path}")

    seen_exact: set[str] = set()
    near = NearDuplicateFilter(opts.dedup_threshold) if 0 < opts.dedup_threshold < 1 else None
    kept: list[dict[str, Any]] = []
    for i, record in enumerate(records):
        screened = screen(record, opts)
        stats.input_characters += screened.input_characters
        stats.truncated += screened.truncated
        if screened.rejected:
            setattr(stats, screened.rejected, getattr(stats, screened.rejected) + 1)
            continue
        text = screened.text
        digest = content_digest(text)
        if digest in seen_exact:
            stats.exact_duplicates += 1
            continue
        seen_exact.add(digest)
        if near is not None and near.is_duplicate(text):
            stats.near_duplicates += 1
            continue
        doc = document(record, text, digest, opts)
        kept.append(doc)
        src = str(doc["source"] or "unknown")
        stats.sources[src] = stats.sources.get(src, 0) + 1
        if i % 50 == 0:
            report(10 + 60 * i / len(records), f"Cleaned {i + 1}/{len(records)} documents")

    stats.kept_documents = len(kept)
    if not kept:
        raise ValueError(nothing_kept(stats))
    check_held_out(opts)
    report(75, "Chunking and splitting train/validation/test")
    rng = random.Random(opts.seed)
    order = list(range(len(kept)))
    rng.shuffle(order)
    counts = held_out_counts(len(kept), opts)
    split_of = {i: "validation" for i in order[: counts["validation"]]}
    split_of.update({i: "test" for i in order[counts["validation"] : counts["validation"] + counts["test"]]})

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    if opts.test_split > 0:
        splits["test"] = []
    for idx, doc in enumerate(kept):
        for row in chunk_rows(doc, opts):
            splits[split_of.get(idx, "train")].append(row)
            stats.output_characters += len(row["content"])
    stats.train_chunks = len(splits["train"])
    stats.validation_chunks = len(splits["validation"])
    stats.test_chunks = len(splits.get("test", []))

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        write_jsonl(rows, output_dir / SPLIT_FILES[split])
    summary = {"options": asdict(opts), "stats": asdict(stats)}
    (output_dir / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(
        95,
        f"Wrote {stats.train_chunks} train / {stats.validation_chunks} validation"
        + (f" / {stats.test_chunks} test" if "test" in splits else "")
        + " chunks",
    )
    return {
        "output_path": str(output_dir),
        "train_path": str(output_dir / SPLIT_FILES["train"]),
        "validation_path": str(output_dir / SPLIT_FILES["validation"]),
        **({"test_path": str(output_dir / SPLIT_FILES["test"])} if "test" in splits else {}),
        "stats": asdict(stats),
        "samples": [r["content"][:300] for r in splits["train"][:3]],
    }
