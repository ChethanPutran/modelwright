"""Turning imported Hub Parquet files with an image column and a caption column into an ``image_text`` dataset (D24).

Layout: ``images/<hash>.<ext>`` (named by a hash of the stored bytes, so equal images are stored once and a re-import
is idempotent) and ``manifest.jsonl``, one JSON object per (image, caption) pair: ``image`` (relative path),
``caption``, ``split``, ``source``, ``license``, ``width``, ``height``. JSON Lines, not CSV, because captions hold
commas, quotes and newlines. A caption column holding a list of strings (several captions per image) gives one row per
caption, at most ``MAX_CAPTIONS_PER_IMAGE``. Images larger than ``MAX_SIDE`` are scaled down and re-encoded; formats
the readers cannot take as they are become PNG or JPEG. Rows with no usable image or caption are counted as skipped.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.features.data_sources.image_folder import ImageImportError, image_columns

logger = logging.getLogger(__name__)

IMAGES_DIR = "images"
MANIFEST = "manifest.jsonl"
BATCH_ROWS = 256
MAX_SIDE = 1024  # longest side kept, in pixels
MAX_CAPTION_CHARS = 2000
MAX_CAPTIONS_PER_IMAGE = 5
KEPT_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}


def caption_columns(schema: Any) -> list[str]:
    """Names of the columns a caption can come from: a string, or a list of strings."""
    import pyarrow as pa

    def is_text(t: Any) -> bool:
        return bool(pa.types.is_string(t) or pa.types.is_large_string(t))

    return [f.name for f in schema if is_text(f.type) or (pa.types.is_list(f.type) and is_text(f.type.value_type))]


def _captions(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    clean = [" ".join(str(c).split())[:MAX_CAPTION_CHARS] for c in items if isinstance(c, str)]
    return [c for c in clean if c][:MAX_CAPTIONS_PER_IMAGE]


def _store_image(data: bytes, images: Path) -> tuple[str, int, int]:
    """Write the image (bounded in size) under its content hash; returns ``(file name, width, height)``."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            width, height = img.size
            suffix = KEPT_FORMATS.get(str(img.format))
            if suffix is None or max(width, height) > MAX_SIDE:
                small = img.copy()
                small.thumbnail((MAX_SIDE, MAX_SIDE))
                width, height = small.size
                buffer = io.BytesIO()
                if "A" in small.getbands() or small.mode == "P":
                    small.convert("RGBA").save(buffer, format="PNG")
                    suffix = ".png"
                else:
                    small.convert("RGB").save(buffer, format="JPEG", quality=90)
                    suffix = ".jpg"
                data = buffer.getvalue()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageImportError(f"the image does not decode ({exc})") from exc
    name = hashlib.sha256(data).hexdigest()[:32] + suffix
    target = images / name
    if not target.exists():
        target.write_bytes(data)
    return name, width, height


def write_image_text(
    files: list[tuple[str, Path]],
    caption_column: str,
    folder: Path,
    check: Callable[[int, int], None],
    *,
    source: str,
    license_id: str | None,
) -> dict[str, Any]:
    """Write the ``(split, parquet path)`` files as an image-text dataset under ``folder``; ``check(done, total)``
    reports progress (and raises to stop). Returns counts for the provenance."""
    import pyarrow.parquet as pq

    first = pq.read_schema(files[0][1])
    columns = image_columns(first)
    if columns is None:
        raise ImageImportError("The files have no image column")
    if caption_column not in caption_columns(first):
        raise ImageImportError(
            f"{caption_column!r} is not a text column; choose one of {', '.join(caption_columns(first)) or 'none'}"
        )
    images = folder / IMAGES_DIR
    images.mkdir(parents=True, exist_ok=True)
    total = sum(pq.ParquetFile(path).metadata.num_rows for _, path in files)
    pairs, skipped, done = 0, 0, 0
    stored: set[str] = set()
    with (folder / MANIFEST).open("w", encoding="utf-8") as manifest:
        for split, path in files:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=BATCH_ROWS, columns=[columns.image, caption_column]
            ):
                for record in batch.to_pylist():
                    done += 1
                    cell = record.get(columns.image)
                    data = cell.get("bytes") if isinstance(cell, dict) else cell
                    captions = _captions(record.get(caption_column))
                    if not data or not captions:
                        skipped += 1
                        continue
                    try:
                        name, width, height = _store_image(bytes(data), images)
                    except ImageImportError as exc:
                        logger.info("Skipped a row of %s: %s", source, exc)
                        skipped += 1
                        continue
                    stored.add(name)
                    for caption in captions:
                        manifest.write(
                            json.dumps(
                                {
                                    "image": f"{IMAGES_DIR}/{name}",
                                    "caption": caption,
                                    "split": split,
                                    "source": source,
                                    "license": license_id,
                                    "width": width,
                                    "height": height,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        pairs += 1
                check(done, total)
    if not pairs:
        raise ImageImportError(f"No row has both an image in {columns.image!r} and a caption in {caption_column!r}")
    return {
        "image_column": columns.image,
        "caption_column": caption_column,
        "pairs": pairs,
        "images": len(stored),
        "skipped": skipped,
        "license": license_id,
    }
