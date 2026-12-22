"""Clean a multimodal dataset (the featurize stage for the ``multimodal`` modality, D24 §3.2).

Each part goes through the cleaner of its kind: images are decoded, scaled to ``max_image_side`` and stored under their
content hash (``image_text.featurize.store_image``); audio clips are probed, dropped over ``max_audio_seconds`` and
copied once under their hash, not re-encoded (``audio_text.featurize.probe``); text parts and the target are
whitespace-normalised and cut to ``max_text_chars``. A row with no parts, an unusable part or an empty target is
dropped and counted by reason, and so is an exact duplicate. A row without a split gets one by its first image (never
one image in two splits), else by its parts, from ``validation_split`` and ``seed``. ``rows_kept`` set to
``one_image_and_text`` also drops the rows a vision-language trainer cannot take (``pairs.is_trainable``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.audio_text.data import AUDIO_DIR, AUDIO_SUFFIXES
from backend.core.engines.ml.modalities.audio_text.featurize import probe
from backend.core.engines.ml.modalities.captioned import file_hash
from backend.core.engines.ml.modalities.image_text.data import IMAGES_DIR, PairError, image_file, read_rows
from backend.core.engines.ml.modalities.image_text.featurize import normalise_caption, split_of, store_image

from .data import MULTIMODAL, PartKind, accepts
from .pairs import kinds_trainable

REPORT_EVERY = 100


class RowsKept(StrEnum):
    ALL = "all"
    ONE_IMAGE_AND_TEXT = "one_image_and_text"


class _RowDroppedError(Exception):
    """A row that is not kept; the message is the reason counted in the statistics."""


def _signature(kinds: list[str]) -> str:
    ordered = sorted(kinds)
    return "+".join(dict.fromkeys(f"{ordered.count(k)}x {k}" if ordered.count(k) > 1 else k for k in ordered))


def _store_audio(source: Path, directory: Path, max_seconds: float) -> str:
    """Copy a clip under its content hash; its manifest name, or ``_RowDroppedError`` when it does not decode or is too long."""
    info = probe(source) if source.suffix.lower() in AUDIO_SUFFIXES else None
    if info is None:
        raise _RowDroppedError("undecodable_audio")
    if info[0] > max_seconds:
        raise _RowDroppedError("audio_too_long")
    name = file_hash(source) + source.suffix.lower()
    if not (directory / name).exists():
        shutil.copyfile(source, directory / name)
    return name


def clean_examples(
    dataset_path: str,
    output_dir: Path,
    *,
    max_image_side: int = 512,
    max_text_chars: int = 500,
    max_audio_seconds: float = 30.0,
    validation_split: float = 0.1,
    seed: int = 0,
    rows_kept: str = RowsKept.ALL,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    if not accepts(root):
        raise PairError(f"Not a multimodal dataset: {root} (a folder with {MULTIMODAL})")
    rows = list(read_rows(root, MULTIMODAL))
    images, clips = output_dir / IMAGES_DIR, output_dir / AUDIO_DIR
    stored_images: dict[Path, str | None] = {}
    stored_audio: dict[Path, str | _RowDroppedError] = {}
    seen: set[str] = set()
    dropped: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    signatures: Counter[str] = Counter()
    kept_media: dict[str, set[str]] = {"image": set(), "audio": set()}
    chars = 0

    def clean_part(raw: Any) -> dict[str, str]:
        if not isinstance(raw, dict):
            raise _RowDroppedError("bad_part")
        try:
            kind = PartKind(str(raw.get("type")))
        except ValueError:
            raise _RowDroppedError("bad_part") from None
        if kind is PartKind.TEXT:
            text = normalise_caption(raw.get("text"), max_text_chars)
            if not text:
                raise _RowDroppedError("empty_text")
            return {"type": kind.value, "text": text}
        source = image_file(root, raw.get("file"))
        if source is None:
            raise _RowDroppedError(f"missing_{kind.value}")
        if kind is PartKind.IMAGE:
            images.mkdir(parents=True, exist_ok=True)
            if source not in stored_images:
                result = store_image(source, images, max_image_side)
                stored_images[source] = result[0] if result else None
            if stored_images[source] is None:
                raise _RowDroppedError("undecodable_image")
            return {"type": kind.value, "file": f"{IMAGES_DIR}/{stored_images[source]}"}
        clips.mkdir(parents=True, exist_ok=True)
        if source not in stored_audio:
            try:
                stored_audio[source] = _store_audio(source, clips, max_audio_seconds)
            except _RowDroppedError as reason:
                stored_audio[source] = reason
        outcome = stored_audio[source]
        if isinstance(outcome, _RowDroppedError):
            raise outcome
        return {"type": kind.value, "file": f"{AUDIO_DIR}/{outcome}"}

    report(2, f"Cleaning {len(rows)} examples")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / MULTIMODAL).open("w", encoding="utf-8") as manifest:
        for done, (_, row) in enumerate(rows, start=1):
            if done % REPORT_EVERY == 0:
                report(2 + 96 * done / len(rows), f"Cleaned {done:,}/{len(rows):,} examples")
            try:
                raw_parts = row.get("parts")
                if not isinstance(raw_parts, list) or not raw_parts:
                    raise _RowDroppedError("no_parts")
                target = normalise_caption(row.get("target"), max_text_chars)
                if not target:
                    raise _RowDroppedError("empty_target")
                parts = [clean_part(raw) for raw in raw_parts]
                signature = _signature([p["type"] for p in parts])
                if rows_kept == RowsKept.ONE_IMAGE_AND_TEXT and not kinds_trainable([p["type"] for p in parts]):
                    raise _RowDroppedError("not_trainable")
            except _RowDroppedError as reason:
                dropped[str(reason)] += 1
                continue
            key = json.dumps([parts, target], sort_keys=True, ensure_ascii=False)
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            first_image = next((p["file"] for p in parts if p["type"] == "image"), None)
            group = first_image or hashlib.sha256(key.encode()).hexdigest()
            split = str(row.get("split") or "") or split_of(group, validation_split, seed)
            extra = {k: v for k, v in row.items() if k not in ("parts", "target", "split")}
            manifest.write(
                json.dumps({"parts": parts, "target": target, "split": split, **extra}, ensure_ascii=False) + "\n"
            )
            splits[split] += 1
            signatures[signature] += 1
            for part in parts:
                if part["type"] in kept_media:
                    kept_media[part["type"]].add(part["file"])
            chars += len(target)
    examples = sum(splits.values())
    if not examples:
        raise PairError(f"No usable examples in {root.name}: {dict(dropped) or 'the manifest is empty'}")
    report(100, "Done")
    lost = sum(dropped.values())
    stats = {
        "examples": examples,
        "signatures": dict(signatures),
        "images": len(kept_media["image"]),
        "audio_clips": len(kept_media["audio"]),
        "splits": dict(splits),
        "dropped": dict(dropped),
        "mean_target_chars": round(chars / examples, 1),
        "max_image_side": max_image_side,
        "max_audio_seconds": max_audio_seconds,
        "rows_kept": str(rows_kept),
    }
    return {
        "output_path": str(output_dir),
        "stats": stats,
        "summary": f"{examples} examples ({', '.join(f'{n} {s}' for s, n in signatures.items())})"
        + (f", {lost} rows dropped" if lost else ""),
    }
