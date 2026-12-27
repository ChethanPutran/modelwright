"""Image transform steps (Pillow): remove bad files, labels from a CSV, resize + normalise, centre crop, augment.

Resize, crop and augment record an operation on each row's ``ImageRef``; pixels are produced when a preview shows a
sample or a build writes the dataset (``rows.materialise``). Remove bad files and labels from CSV read files now.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import Field, field_validator

from backend.core.engines.ml.modalities.image.transforms import random_augment_op
from backend.core.features.data_pipelines.rows import IMAGENET_MEAN, IMAGENET_STD, Row, RunContext, StepError, seeded
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt

JITTER_NAMES = ("brightness", "contrast", "saturation")
MAX_JITTER = 0.9
JITTER_WORDS = 2  # a name and an amount


# ----------------------------------------------------------------------------------------------- remove bad files


class RemoveBadFilesSettings(StepSettings):
    corrupt: bool = Field(default=True, json_schema_extra={"label": "Corrupt files", "type": "boolean"})
    duplicates: bool = Field(default=True, json_schema_extra={"label": "Duplicates", "type": "boolean"})


def _decodes(path: str) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (OSError, SyntaxError, ValueError, UnidentifiedImageError):
        return False


def _digest(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            sha.update(chunk)
    return sha.hexdigest()


def run_remove_bad_files(node_id: str, s: RemoveBadFilesSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    seen: set[str] = set()
    out, corrupt, duplicate = [], 0, 0
    for row in rows:
        ctx.checkpoint()
        if row.image is None:
            out.append(row)
            continue
        if s.corrupt and not _decodes(row.image.path):
            corrupt += 1
            continue
        if s.duplicates:
            digest = _digest(row.image.path)
            if digest in seen:
                duplicate += 1
                continue
            seen.add(digest)
        out.append(row)
    removed = [f"{corrupt} corrupt"] if s.corrupt else []
    removed += [f"{duplicate} duplicate"] if s.duplicates else []
    return StepResult(out, outputs=f"removed {' · '.join(removed)}" if removed else None)


def _bad_files_summary(s: RemoveBadFilesSettings) -> str:
    return " · ".join(name for name, on in (("corrupt", s.corrupt), ("duplicates", s.duplicates)) if on) or "off"


# ----------------------------------------------------------------------------------------------- labels from CSV


class LabelsFromCsvSettings(StepSettings):
    file: str = Field(
        default="",
        description="Relative paths are read from the source folder",
        json_schema_extra={"label": "CSV file", "type": "text"},
    )
    column: str = Field(default="", json_schema_extra={"label": "Label column", "type": "text"})
    key_column: str = Field(
        default="",
        description="Column with the file name; empty = 'file' if present, else the first column",
        json_schema_extra={"label": "File name column", "type": "text"},
    )
    drop_unlabelled: bool = Field(
        default=True, json_schema_extra={"label": "Drop images without a label", "type": "boolean"}
    )


def _labels_path(node_id: str, s: LabelsFromCsvSettings, rows: list[Row], ctx: RunContext) -> Path:
    if not s.file:
        raise StepError("Enter the CSV file with the labels", node_id, "file")
    path = Path(s.file)
    if not path.is_absolute():
        root = next((row.image.root for row in rows if row.image is not None), None)
        if root is None:
            raise StepError("A relative CSV path needs an image source upstream", node_id, "file")
        path = Path(root) / path
    resolved = ctx.check_path(str(path))
    if not resolved.is_file():
        raise StepError(f"{s.file} was not found", node_id, "file")
    return resolved


def _label_map(node_id: str, s: LabelsFromCsvSettings, path: Path) -> dict[str, Any]:
    if not s.column:
        raise StepError("Enter the label column", node_id, "column")
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        key = s.key_column or ("file" if "file" in header else (header[0] if header else ""))
        for name, wanted in (("key_column", key), ("column", s.column)):
            if wanted not in header:
                raise StepError(f"{path.name} has no column {wanted!r} (columns: {', '.join(header)})", node_id, name)
        return {(record.get(key) or "").strip(): record.get(s.column) for record in reader}


def run_labels_from_csv(node_id: str, s: LabelsFromCsvSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    path = _labels_path(node_id, s, rows, ctx)
    labels = _label_map(node_id, s, path)
    out, missing = [], 0
    for row in rows:
        ctx.checkpoint()
        name = str(row.fields.get("file") or row.id)
        candidates = (name, Path(name).name, Path(name).stem)
        label = next((labels[c] for c in candidates if labels.get(c) not in (None, "")), None)
        if label is None:
            missing += 1
            if s.drop_unlabelled:
                continue
        out.append(row.with_fields(label=label))
    warnings: list[tuple[str, str | None]] = []
    if missing:
        action = "dropped" if s.drop_unlabelled else "kept without a label"
        warnings.append((f"{missing} of {len(rows)} images have no label in {path.name} ({action})", "file"))
    return StepResult(out, warnings=warnings)


# ------------------------------------------------------------------------------------------- resize, crop, augment


class ResizeSettings(StepSettings):
    size: int = Field(default=224, ge=16, le=1024, json_schema_extra={"label": "Size, px", "type": "number"})
    normalise: Literal["imagenet", "none"] = Field(
        default="imagenet",
        description="Recorded in the dataset manifest for the loader; files keep 8-bit pixels",
        json_schema_extra={
            "label": "Normalise",
            "type": "select",
            "options": [opt("imagenet", "ImageNet"), opt("none", "None")],
        },
    )


def _for_images(rows: list[Row], change: Any) -> list[Row]:
    return [row if row.image is None else replace(row, image=change(row.image)) for row in rows]


def run_resize(node_id: str, s: ResizeSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    def change(ref: Any) -> Any:
        ref = ref.with_op({"op": "resize", "size": s.size})
        if s.normalise == "imagenet":
            ref = ref.with_op({"op": "normalise", "name": "imagenet", "mean": IMAGENET_MEAN, "std": IMAGENET_STD})
        return ref

    return StepResult(_for_images(rows, change))


class CropSettings(StepSettings):
    width: int = Field(default=224, ge=8, le=4096, json_schema_extra={"label": "Width, px", "type": "number"})
    height: int = Field(default=224, ge=8, le=4096, json_schema_extra={"label": "Height, px", "type": "number"})


def run_crop(node_id: str, s: CropSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    return StepResult(_for_images(rows, lambda ref: ref.with_op({"op": "crop", "width": s.width, "height": s.height})))


def parse_jitter(text: str) -> dict[str, float]:
    """'brightness 0.2 · contrast 0.2' -> {'brightness': 0.2, 'contrast': 0.2}."""
    out: dict[str, float] = {}
    for part in re.split(r"[·,;]", text):
        words = part.split()
        if not words:
            continue
        if len(words) != JITTER_WORDS or words[0].lower() not in JITTER_NAMES:
            raise ValueError(f"write it as '{JITTER_NAMES[0]} 0.2 · {JITTER_NAMES[1]} 0.2' ({', '.join(JITTER_NAMES)})")
        amount = float(words[1])
        if not 0 <= amount <= MAX_JITTER:
            raise ValueError(f"{words[0]} must be between 0 and {MAX_JITTER}")
        out[words[0].lower()] = amount
    return out


class AugmentSettings(StepSettings):
    apply_to: Literal["train", "all"] = Field(
        default="train",
        json_schema_extra={
            "label": "Apply to",
            "type": "select",
            "options": [opt("train", "Train only"), opt("all", "All splits")],
        },
    )
    hflip_p: float = Field(
        default=0.5, ge=0, le=1, json_schema_extra={"label": "Horizontal flip", "type": "probability"}
    )
    rotation_degrees: float = Field(
        default=15, ge=0, le=45, json_schema_extra={"label": "Rotation, degrees", "type": "slider"}
    )
    colour_jitter: str = Field(
        default="brightness 0.2 · contrast 0.2", json_schema_extra={"label": "Colour jitter", "type": "text"}
    )
    copies: int = Field(default=2, ge=1, le=10, json_schema_extra={"label": "Copies per image", "type": "number"})
    online: bool = Field(
        default=False,
        description="Write no copies: the image trainer draws a new augmentation for every training batch",
        json_schema_extra={"label": "At load time (per batch)", "type": "boolean"},
    )

    @field_validator("colour_jitter")
    @classmethod
    def _jitter(cls, value: str) -> str:
        parse_jitter(value)
        return value


def run_augment(node_id: str, s: AugmentSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    jitter = parse_jitter(s.colour_jitter)
    warnings: list[tuple[str, str | None]] = []
    if s.apply_to == "train" and not any("split" in row.fields for row in rows):
        warnings.append(("No split column: add a Split step before Augment, or apply it to all rows", "apply_to"))
    if s.online:
        # Recorded on each image for the dataset manifest; the trainer's loader applies it (ISS-0157).
        spec = {"op": "online_augment", "hflip_p": s.hflip_p, "rotation_degrees": s.rotation_degrees, "jitter": jitter}
        return StepResult(_for_images(rows, lambda ref: ref.with_op(spec)))
    out = []
    for row in rows:
        ctx.checkpoint()
        out.append(replace(row, variant=row.variant or "original"))
        if row.image is None or (s.apply_to == "train" and row.fields.get("split") != "train"):
            continue
        for copy in range(1, s.copies + 1):
            op = random_augment_op(seeded(row.id, copy, node_id), s.hflip_p, s.rotation_degrees, jitter)
            out.append(Row(f"{row.id}~aug{copy}", row.fields, row.image.with_op(op), "augmented"))
    return StepResult(out, warnings=warnings)


def _augment_summary(s: AugmentSettings) -> str:
    parts = ["flip"] if s.hflip_p > 0 else []
    parts += ["rotate"] if s.rotation_degrees > 0 else []
    parts += ["jitter"] if parse_jitter(s.colour_jitter) else []
    if s.online:
        return f"{' · '.join(parts) or 'none'} · per batch"
    return f"{' · '.join(parts) or 'copies'} · ×{s.copies}"


STEPS = [
    StepDef(
        id="remove_bad_files",
        name="Remove bad files",
        category="transform",
        icon="fileX",
        modalities=("image",),
        description="Drops images that do not decode and exact duplicates (same bytes).",
        settings=RemoveBadFilesSettings,
        run=run_remove_bad_files,
        summary=_bad_files_summary,
    ),
    StepDef(
        id="labels_from_csv",
        name="Labels from CSV",
        category="transform",
        icon="labeling",
        modalities=("image",),
        description="Joins a label column from a CSV file by file name.",
        settings=LabelsFromCsvSettings,
        run=run_labels_from_csv,
        summary=lambda s: f"{s.file or 'no file'} · {s.column or 'no column'}",
    ),
    StepDef(
        id="resize_normalise",
        name="Resize + normalise",
        category="transform",
        icon="resize",
        modalities=("image",),
        description="Resizes images to a square; the normalisation is recorded for the loader.",
        settings=ResizeSettings,
        run=run_resize,
        summary=lambda s: f"{s.size} × {s.size} · {'ImageNet' if s.normalise == 'imagenet' else 'no normalisation'}",
    ),
    StepDef(
        id="center_crop",
        name="Centre crop",
        category="transform",
        icon="crop",
        modalities=("image",),
        description="Crops the centre of each image to a size (smaller images keep their size).",
        settings=CropSettings,
        run=run_crop,
        summary=lambda s: f"{s.width} × {s.height}",
    ),
    StepDef(
        id="augment",
        name="Augment",
        category="transform",
        icon="automations",
        modalities=("image",),
        description="Random flips, rotations and colour jitter: written as copies, or drawn per batch at load time.",
        settings=AugmentSettings,
        run=run_augment,
        summary=_augment_summary,
    ),
]
