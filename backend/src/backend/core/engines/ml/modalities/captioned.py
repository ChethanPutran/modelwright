"""Cleaning of a media-plus-text dataset (``<dir>/<file>`` plus ``manifest.jsonl``), shared by the video-text and
audio-text featurizers (D24): drop rows whose file is missing, outside the folder, of another type, undecodable or
longer than ``max_seconds`` and rows with no text; normalise and truncate the text; remove exact duplicates; copy each
file once under its content hash (not re-encoded); give rows without a split one by file, from ``validation_split``
and ``seed``. The output has the same layout."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.image_text.data import MANIFEST, PairError, image_file, read_rows
from backend.core.engines.ml.modalities.image_text.featurize import normalise_caption, split_of

REPORT_EVERY = 50
# What a probe reports: the length and extra facts for the manifest (video: width, height; audio: sample rate).
Probe = Callable[[Path], tuple[float, dict[str, Any]] | None]


@dataclass(frozen=True)
class Layout:
    """How one media kind names things in the manifest."""

    label: str  # "video" or "audio", for messages and statistics
    directory: str  # "videos" or "audio"
    file_key: str  # manifest key of the file: "video" / "audio"
    text_key: str  # manifest key of the text: "caption" / "transcript"
    suffixes: frozenset[str]
    probe: Probe


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()[:32]


def clean_media_pairs(
    layout: Layout,
    dataset_path: str,
    output_dir: Path,
    *,
    max_seconds: float,
    max_text_chars: int,
    validation_split: float,
    seed: int,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    if not ((root / MANIFEST).is_file() and (root / layout.directory).is_dir()):
        raise PairError(f"Not a {layout.label}-text dataset: {root} (a folder with {layout.directory}/ and {MANIFEST})")
    rows = list(read_rows(root))
    files = output_dir / layout.directory
    files.mkdir(parents=True, exist_ok=True)
    stored: dict[
        Path, tuple[str, float, dict[str, Any]] | str
    ] = {}  # source -> (name, seconds, facts) or a drop reason
    seen: set[tuple[str, str]] = set()
    dropped: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    kept: set[str] = set()
    chars, seconds_total = 0, 0.0
    report(2, f"Cleaning {len(rows)} pairs")
    with (output_dir / MANIFEST).open("w", encoding="utf-8") as manifest:
        for done, (_, row) in enumerate(rows, start=1):
            if done % REPORT_EVERY == 0:
                report(2 + 96 * done / len(rows), f"Cleaned {done:,}/{len(rows):,} pairs")
            text = normalise_caption(row.get(layout.text_key), max_text_chars)
            if not text:
                dropped[f"empty_{layout.text_key}"] += 1
                continue
            source = image_file(root, row.get(layout.file_key))
            if source is None:
                dropped[f"missing_{layout.label}"] += 1
                continue
            if source not in stored:
                info = layout.probe(source) if source.suffix.lower() in layout.suffixes else None
                if info is None:
                    stored[source] = f"undecodable_{layout.label}"
                elif info[0] > max_seconds:
                    stored[source] = "too_long"
                else:
                    name = _file_hash(source) + source.suffix.lower()
                    if not (files / name).exists():
                        shutil.copyfile(source, files / name)
                    stored[source] = (name, *info)
            result = stored[source]
            if isinstance(result, str):
                dropped[result] += 1
                continue
            name, seconds, facts = result
            if (name, text) in seen:
                dropped["duplicate"] += 1
                continue
            seen.add((name, text))
            split = str(row.get("split") or "") or split_of(name, validation_split, seed)
            skip = {layout.file_key, layout.text_key, "split", "duration", *facts}
            extra = {k: v for k, v in row.items() if k not in skip}
            manifest.write(
                json.dumps(
                    {
                        layout.file_key: f"{layout.directory}/{name}",
                        layout.text_key: text,
                        "split": split,
                        **extra,
                        "duration": round(seconds, 3),
                        **facts,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            splits[split] += 1
            if name not in kept:
                kept.add(name)
                seconds_total += seconds
            chars += len(text)
    pairs = sum(splits.values())
    if not pairs:
        raise PairError(f"No usable pairs in {root.name}: {dict(dropped) or 'the manifest is empty'}")
    report(100, "Done")
    lost = sum(dropped.values())
    unit = f"{layout.label}s"
    return {
        "output_path": str(output_dir),
        "stats": {
            "pairs": pairs,
            unit: len(kept),
            "seconds": round(seconds_total, 1),
            "splits": dict(splits),
            "dropped": dict(dropped),
            f"mean_{layout.text_key}_chars": round(chars / pairs, 1),
            "max_seconds": max_seconds,
        },
        "summary": f"{pairs} pairs of {len(kept)} {layout.label} files ({seconds_total:.0f} s)"
        + (f", {lost} rows dropped" if lost else ""),
    }
