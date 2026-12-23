"""Writes the rows of a build as dataset files, plus ``dataset.json`` (rows, splits, schema, normalisation, online
augmentation, source); the image trainer compiles the last two into its loader transform.

- ``image_folder``: ``<label>/<name>.png|jpg`` (``unlabelled/`` without a label), the layout the image trainer reads,
  and ``manifest.csv`` with each file's split and values.
- ``image_text``: ``images/<name>`` and ``manifest.jsonl``, one object per image with ``image``, ``caption`` and the
  row's other values: the image-text dataset of D24 §3.
- ``audio_folder``: ``<label>/<name>.wav`` and ``manifest.csv``, the layout the audio modality reads.
- ``audio_text``: ``audio/<name>.wav`` and ``manifest.jsonl`` with ``audio``, ``transcript`` and the row's other
  values (D24 §3.1).
- ``csv`` / ``jsonl`` / ``parquet``: ``data.<ext>``; images, if any, under ``images/`` with their path in ``image``,
  and clips under ``audio/`` with theirs in ``audio``.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import UnidentifiedImageError

from backend.core.engines.datasets import variants
from backend.core.features.data_pipelines import profile
from backend.core.features.data_pipelines.rows import Row, StepError, materialise
from backend.core.features.data_pipelines.steps.output import OutputSettings

SAFE_NAME = re.compile(r"[^A-Za-z0-9._~-]+")
JPEG_SUFFIXES = {".jpg", ".jpeg"}
MANIFEST = "dataset.json"


def _file_name(row: Row) -> str:
    """A flat, safe file name from the row id ('cats/a.jpg~aug1' -> 'cats__a~aug1.jpg')."""
    base, _, copy = row.id.partition("~")
    source = Path(row.image.path if row.image else base)
    stem = SAFE_NAME.sub("_", Path(base).with_suffix("").as_posix().replace("/", "__")).strip("._") or "image"
    suffix = ".jpg" if source.suffix.lower() in JPEG_SUFFIXES else ".png"
    return f"{stem}{'~' + SAFE_NAME.sub('_', copy) if copy else ''}{suffix}"


def _write_image(row: Row, folder: Path, node_id: str) -> Path:
    if row.image is None:
        raise StepError(f"Row {row.id} has no image", node_id)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / _file_name(row)
    counter = 1
    while target.exists():  # two ids that flatten to one name
        counter += 1
        target = target.with_name(f"{target.stem}-{counter}{target.suffix}")
    try:
        img = materialise(row.image)
    except (OSError, UnidentifiedImageError) as exc:
        raise StepError(
            f"{Path(row.image.path).name} does not decode ({exc}); add a 'Remove bad files' step", node_id
        ) from exc
    if target.suffix == ".jpg":
        img.save(target, format="JPEG", quality=95)
    else:
        img.save(target, format="PNG")
    return target


def _write_audio(row: Row, folder: Path, node_id: str) -> Path:
    """Copy the row's clip (a WAV file a generator wrote in the run's work folder) under ``folder``."""
    source = Path(row.audio) if row.audio else None
    if source is None or not source.is_file():
        raise StepError(f"Row {row.id} has no audio clip", node_id)
    folder.mkdir(parents=True, exist_ok=True)
    stem = SAFE_NAME.sub("_", row.id.replace("/", "__")).strip("._") or "clip"
    target = folder / f"{stem}.wav"
    counter = 1
    while target.exists():
        counter += 1
        target = target.with_name(f"{stem}-{counter}.wav")
    shutil.copyfile(source, target)
    return target


def _write_table(records: list[dict[str, Any]], names: list[str], fmt: str, folder: Path) -> Path:
    if fmt == "csv":
        path = folder / "data.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=names)
            writer.writeheader()
            writer.writerows(records)
    elif fmt == "jsonl":
        path = folder / "data.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = folder / "data.parquet"
        pq.write_table(pa.Table.from_pylist(records), path)
    return path


def write_dataset(
    rows: list[Row],
    settings: OutputSettings,
    folder: Path,
    node_id: str,
    checkpoint: Callable[[], None],
    report: Callable[[int, int], None],
) -> tuple[Path, dict[str, Any]]:
    """Write ``rows`` under ``folder``; returns the dataset path (the folder, or the table file) and the manifest."""
    if not rows:
        raise StepError("No rows reach 'Write dataset'; nothing to write", node_id)
    names = profile.columns(rows)
    has_images = any(row.image is not None for row in rows)
    records: list[dict[str, Any]] = []
    synthetic_rows: list[int] = []  # positions in the written table, and the image files, of synthetic rows
    synthetic_files: list[str] = []
    for index, row in enumerate(rows, start=1):
        checkpoint()
        record = dict(row.fields)
        if settings.format == "image_folder":
            label = str(row.fields.get("label") or "unlabelled")
            written = _write_image(row, folder / SAFE_NAME.sub("_", label).strip("._"), node_id)
            record = {
                "file": written.relative_to(folder).as_posix(),
                **{k: v for k, v in record.items() if k != "file"},
            }
        elif settings.format == "audio_folder":
            label = str(row.fields.get("label") or "unlabelled")
            written = _write_audio(row, folder / SAFE_NAME.sub("_", label).strip("._"), node_id)
            record = {
                "file": written.relative_to(folder).as_posix(),
                **{k: v for k, v in record.items() if k != "file"},
            }
        elif row.image is not None:
            record["image"] = _write_image(row, folder / "images", node_id).relative_to(folder).as_posix()
        if row.audio is not None and settings.format != "audio_folder":
            record["audio"] = _write_audio(row, folder / "audio", node_id).relative_to(folder).as_posix()
        records.append(record)
        if row.variant == "synthetic":
            synthetic_rows.append(index - 1)
            in_folder = settings.format in ("image_folder", "audio_folder")
            image_file = record.get("file") if in_folder else record.get("image") or record.get("audio")
            if image_file:
                synthetic_files.append(str(image_file))
        report(index, len(rows))
    if settings.format in ("image_folder", "audio_folder"):
        manifest_names = ["file", *[n for n in names if n != "file"]]
        with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=manifest_names, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        path = folder
    elif settings.format in ("image_text", "audio_text"):
        with (folder / "manifest.jsonl").open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        path = folder
    else:
        has_audio = any(row.audio is not None for row in rows)
        table_names = [*names, *(["image"] if has_images else []), *(["audio"] if has_audio else [])]
        path = _write_table(records, table_names, settings.format, folder)  # a stage reads the table file
    variants.write(folder, synthetic_rows, synthetic_files)  # the explorer's synthetic filter (D25 §3)
    first_image = next((row.image for row in rows if row.image is not None), None)
    manifest: dict[str, Any] = {
        "rows": len(rows),
        "format": settings.format,
        "splits": dict(Counter(str(r.fields["split"]) for r in rows if "split" in r.fields)),
        "schema": profile.schema(rows, profile.image_sizes(rows)),
        "normalisation": first_image.normalisation() if first_image else None,
        "online_augment": first_image.online_augment() if first_image else None,
    }
    return path, manifest


def write_manifest(folder: Path, manifest: dict[str, Any]) -> None:
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
