"""Clean an image-text dataset (the featurize stage for the ``image_text`` modality, D24 §3).

Rows whose image is missing, outside the folder or does not decode, and rows with an empty caption, are dropped and
counted. Captions are whitespace-normalised and cut to ``max_caption_chars``; exact duplicate (image, caption) pairs
are removed; images over ``max_image_side`` are scaled down. Images are stored under their content hash, so a picture
used by several captions is one file. A row without a split gets one by image (never one image in two splits), from
``validation_split`` and ``seed``. The output has the same layout, so a trainer reads it with ``data.read_pairs``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .data import DEFAULT_SPLIT, IMAGES_DIR, MANIFEST, PairError, accepts, image_file, read_rows

VALIDATION_SPLIT = "validation"
KEPT_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
REPORT_EVERY = 200


def split_of(image_hash: str, validation_split: float, seed: int) -> str:
    """Deterministic split by image: a hash of (seed, image) mapped to [0, 1)."""
    digest = hashlib.sha256(f"{seed}:{image_hash}".encode()).digest()
    return VALIDATION_SPLIT if int.from_bytes(digest[:8], "big") / 2**64 < validation_split else DEFAULT_SPLIT


def normalise_caption(caption: Any, limit: int) -> str:
    return " ".join(caption.split())[:limit].strip() if isinstance(caption, str) else ""


def store_image(source: Path, images: Path, max_side: int) -> tuple[str, int, int] | None:
    """Copy or shrink ``source`` into ``images`` under its content hash; ``(name, width, height)``, None if undecodable."""
    from PIL import Image, UnidentifiedImageError

    data = source.read_bytes()
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            width, height = img.size
            suffix = KEPT_FORMATS.get(str(img.format))
            if suffix is None or max(width, height) > max_side:
                small = img.copy()
                small.thumbnail((max_side, max_side))
                width, height = small.size
                buffer = io.BytesIO()
                if "A" in small.getbands() or small.mode == "P":
                    small.convert("RGBA").save(buffer, format="PNG")
                    suffix = ".png"
                else:
                    small.convert("RGB").save(buffer, format="JPEG", quality=90)
                    suffix = ".jpg"
                data = buffer.getvalue()
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    name = hashlib.sha256(data).hexdigest()[:32] + suffix
    target = images / name
    if not target.exists():
        part = target.with_name(f"{name}.{os.getpid()}.part")  # written whole, then moved: parallel writers of one image
        part.write_bytes(data)
        os.replace(part, target)
    return name, width, height


def manifest_line(
    name: str, caption: str, split: str, row: dict[str, Any], width: int, height: int
) -> str:
    """One line of the output manifest (the same for every engine, so their outputs are identical)."""
    extra = {k: v for k, v in row.items() if k not in ("image", "caption", "split", "width", "height")}
    entry = {"image": f"{IMAGES_DIR}/{name}", "caption": caption, "split": split, **extra, "width": width, "height": height}
    return json.dumps(entry, ensure_ascii=False) + "\n"


def clean_pairs(
    dataset_path: str,
    output_dir: Path,
    *,
    max_image_side: int = 512,
    max_caption_chars: int = 500,
    validation_split: float = 0.1,
    seed: int = 0,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    if not accepts(root):
        raise PairError(f"Not an image-text dataset: {root} (a folder with {IMAGES_DIR}/ and {MANIFEST})")
    rows = list(read_rows(root))
    images = output_dir / IMAGES_DIR
    images.mkdir(parents=True, exist_ok=True)
    stored: dict[Path, tuple[str, int, int] | None] = {}  # source file -> stored image (None: undecodable)
    seen: set[tuple[str, str]] = set()
    dropped: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    kept_images: set[str] = set()
    chars = 0
    report(2, f"Cleaning {len(rows)} pairs")
    with (output_dir / MANIFEST).open("w", encoding="utf-8") as manifest:
        for done, (_, row) in enumerate(rows, start=1):
            if done % REPORT_EVERY == 0:
                report(2 + 96 * done / len(rows), f"Cleaned {done:,}/{len(rows):,} pairs")
            caption = normalise_caption(row.get("caption"), max_caption_chars)
            if not caption:
                dropped["empty_caption"] += 1
                continue
            source = image_file(root, row.get("image"))
            if source is None:
                dropped["missing_image"] += 1
                continue
            if source not in stored:
                stored[source] = store_image(source, images, max_image_side)
            result = stored[source]
            if result is None:
                dropped["undecodable_image"] += 1
                continue
            name, width, height = result
            if (name, caption) in seen:
                dropped["duplicate"] += 1
                continue
            seen.add((name, caption))
            split = str(row.get("split") or "") or split_of(name, validation_split, seed)
            manifest.write(manifest_line(name, caption, split, row, width, height))
            splits[split] += 1
            kept_images.add(name)
            chars += len(caption)
    pairs = sum(splits.values())
    if not pairs:
        raise PairError(f"No usable pairs in {root.name}: {dict(dropped) or 'the manifest is empty'}")
    report(100, "Done")
    stats = {
        "pairs": pairs,
        "images": len(kept_images),
        "splits": dict(splits),
        "dropped": dict(dropped),
        "mean_caption_chars": round(chars / pairs, 1),
        "max_image_side": max_image_side,
    }
    lost = sum(dropped.values())
    return {
        "output_path": str(output_dir),
        "stats": stats,
        "summary": f"{pairs} pairs of {len(kept_images)} images ({lost} rows dropped)"
        if lost
        else f"{pairs} pairs of {len(kept_images)} images",
    }
