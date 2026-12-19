"""Turning imported Hub Parquet files with an image column into an image folder (ISS-0150).

The Hub stores an ``Image`` feature in Parquet as a struct ``{bytes, path}``. An import whose files have one is written
in the layout the image trainer, labeling and data pipelines read: ``<class>/<split>-<n>.<ext>`` (``unlabelled/``
without a label column) plus ``manifest.csv`` with each file's split, label and the other scalar columns, as a data
pipeline's image-folder output does. The class comes from the first ``ClassLabel`` feature in the files' Hugging Face
metadata (its names), else from a column called ``label`` or ``labels``. Encoded image bytes are copied as they are;
only formats the trainer cannot read are re-encoded as PNG.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.engines.datasets.store import safe_filename

logger = logging.getLogger(__name__)

HF_METADATA_KEY = b"huggingface"
LABEL_COLUMNS = ("label", "labels")
UNLABELLED = "unlabelled"
MANIFEST = "manifest.csv"
BATCH_ROWS = 256
# Pillow format -> file suffix of formats the image readers accept as they are.
KEPT_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "GIF": ".gif", "BMP": ".bmp", "WEBP": ".webp"}


class ImageImportError(ValueError):
    """The image column cannot be written as an image folder."""


@dataclass
class ImageColumns:
    image: str
    label: str | None
    class_names: list[str]
    extra: list[str]  # scalar columns kept in the manifest


def _features(schema: Any) -> dict[str, Any]:
    raw = (schema.metadata or {}).get(HF_METADATA_KEY)
    if not raw:
        return {}
    try:
        features = json.loads(raw).get("info", {}).get("features") or {}
    except (ValueError, AttributeError):
        return {}
    return features if isinstance(features, dict) else {}


def _is_image_struct(field_type: Any) -> bool:
    import pyarrow as pa

    if not pa.types.is_struct(field_type):
        return False
    names = {field_type.field(i).name for i in range(field_type.num_fields)}
    return "bytes" in names


def _feature_type(feature: Any) -> str | None:
    """A feature's ``_type`` (None for a list, i.e. a ``Sequence``)."""
    return str(feature.get("_type")) if isinstance(feature, dict) else None


def image_columns(schema: Any) -> ImageColumns | None:
    """The image column (an ``Image`` feature, or a ``{bytes, path}`` struct) and the label of a Parquet schema."""
    import pyarrow as pa

    features = _features(schema)
    images = [
        f.name
        for f in schema
        if _feature_type(features.get(f.name)) == "Image" or (f.name not in features and _is_image_struct(f.type))
    ]
    if not images:
        return None
    label, names = None, []
    for name, feature in features.items():
        if isinstance(feature, dict) and feature.get("_type") == "ClassLabel" and name in schema.names:
            label, names = name, [str(n) for n in feature.get("names") or []]
            break
    if label is None:
        label = next((c for c in LABEL_COLUMNS if c in schema.names), None)
    scalar = (pa.types.is_integer, pa.types.is_floating, pa.types.is_string, pa.types.is_boolean)
    extra = [f.name for f in schema if f.name not in (images[0], label) and any(check(f.type) for check in scalar)]
    if len(images) > 1:
        logger.info("Parquet files have image columns %s; writing %s", images, images[0])
    return ImageColumns(images[0], label, names, extra)


def _class_name(value: Any, names: list[str]) -> str:
    if value is None:
        return UNLABELLED
    if names and isinstance(value, int) and 0 <= value < len(names):
        value = names[value]
    return safe_filename(str(value))


def _write_image(data: bytes, target_stem: Path) -> Path:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            suffix = KEPT_FORMATS.get(str(img.format))
            if suffix is None:
                target = target_stem.with_suffix(".png")
                img.save(target, format="PNG")
                return target
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageImportError(f"An image of {target_stem.name} does not decode ({exc})") from exc
    target = target_stem.with_suffix(suffix)
    target.write_bytes(data)
    return target


def write_image_folder(
    files: list[tuple[str, Path]],
    columns: ImageColumns,
    folder: Path,
    check: Callable[[int, int], None],
) -> dict[str, Any]:
    """Write the ``(split, parquet path)`` files' images under ``folder``; ``check(done, total)`` reports progress
    (and raises to stop). Returns counts for the provenance."""
    import pyarrow.parquet as pq

    folder.mkdir(parents=True, exist_ok=True)
    total = sum(pq.ParquetFile(path).metadata.num_rows for _, path in files)
    wanted = [columns.image, *([columns.label] if columns.label else []), *columns.extra]
    written, skipped, done = 0, 0, 0
    counters: dict[str, int] = {}
    with (folder / MANIFEST).open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["file", "split", "label", *columns.extra])
        writer.writeheader()
        for split, path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=wanted):
                for record in batch.to_pylist():
                    done += 1
                    cell = record.get(columns.image)
                    data = cell.get("bytes") if isinstance(cell, dict) else cell
                    if not data:
                        skipped += 1
                        continue
                    label = _class_name(record.get(columns.label) if columns.label else None, columns.class_names)
                    split_name = safe_filename(split)
                    counters[split_name] = counters.get(split_name, 0) + 1
                    (folder / label).mkdir(exist_ok=True)
                    target = _write_image(bytes(data), folder / label / f"{split_name}-{counters[split_name]:06d}")
                    written += 1
                    writer.writerow(
                        {
                            "file": target.relative_to(folder).as_posix(),
                            "split": split,
                            "label": "" if label == UNLABELLED else label,
                            **{c: record.get(c) for c in columns.extra},
                        }
                    )
                check(done, total)
    if not written:
        raise ImageImportError(f"The image column {columns.image!r} holds no images")
    return {"image_column": columns.image, "label_column": columns.label, "images": written, "skipped": skipped}
