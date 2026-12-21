"""Read an image-annotation dataset: ``images/<name>`` plus ``annotations.jsonl``, one JSON object per image::

    {"image": "images/ab12.jpg", "annotations": [{"label": "cat", "bbox": [x, y, width, height]}], "split": "train",
     "width": W, "height": H}

``bbox`` is in pixels of the stored image, top-left corner first (the COCO convention). An image with an empty
``annotations`` list is a valid negative example. ``split``, ``width``, ``height`` and other keys are optional."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.modalities.image_text.data import DEFAULT_SPLIT, IMAGES_DIR, PairError, image_file

ANNOTATIONS = "annotations.jsonl"
BBOX_VALUES = 4  # x, y, width, height


@dataclass(frozen=True)
class Box:
    label: str
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class AnnotatedImage:
    image: Path
    boxes: list[Box]
    split: str = DEFAULT_SPLIT
    extra: dict[str, Any] = field(default_factory=dict)  # width, height, source, license, ...


def accepts(path: Path) -> bool:
    """True for a folder with ``annotations.jsonl`` and ``images/``."""
    return path.is_dir() and (path / ANNOTATIONS).is_file() and (path / IMAGES_DIR).is_dir()


def read_rows(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    with (path / ANNOTATIONS).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise PairError(f"{ANNOTATIONS} line {number} is not JSON ({exc})") from exc
            if not isinstance(row, dict):
                raise PairError(f"{ANNOTATIONS} line {number} is not a JSON object")
            rows.append((number, row))
    return rows


def parse_box(raw: Any) -> Box | None:
    """A ``{"label", "bbox": [x, y, w, h]}`` object as a Box, None when the label is empty or the box is not four finite
    numbers with a positive width and height."""
    if not isinstance(raw, dict) or not isinstance(raw.get("label"), str) or not raw["label"].strip():
        return None
    bbox = raw.get("bbox")
    if (
        not isinstance(bbox, list)
        or len(bbox) != BBOX_VALUES
        or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in bbox)
    ):
        return None
    x, y, w, h = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    return Box(raw["label"].strip(), x, y, w, h)


def read_images(path: Path, split: str | None = None) -> list[AnnotatedImage]:
    """Every image (of one ``split`` when given). A row with a missing or outside image or a malformed box is an
    error, and so is a box outside the image when the row states ``width`` and ``height``: clean the dataset with the
    featurize stage first."""
    if not accepts(path):
        raise DataError(f"Not an image-annotation dataset: {path}")
    out = []
    for number, row in read_rows(path):
        image = image_file(path, row.get("image"))
        if image is None:
            raise PairError(
                f"{ANNOTATIONS} line {number}: image {row.get('image')!r} is missing or outside the dataset"
            )
        raw_boxes = row.get("annotations")
        if not isinstance(raw_boxes, list):
            raise PairError(f"{ANNOTATIONS} line {number}: annotations must be a list")
        boxes = []
        for raw in raw_boxes:
            box = parse_box(raw)
            if box is None:
                raise PairError(
                    f"{ANNOTATIONS} line {number}: a box needs a label and a bbox of [x, y, width, height] above 0"
                )
            width, height = row.get("width"), row.get("height")
            if isinstance(width, int | float) and isinstance(height, int | float):
                if box.x < 0 or box.y < 0 or box.x + box.width > width + 1e-6 or box.y + box.height > height + 1e-6:
                    raise PairError(
                        f"{ANNOTATIONS} line {number}: the box of {box.label!r} lies outside the {width}x{height} image"
                    )
            boxes.append(box)
        row_split = str(row.get("split") or DEFAULT_SPLIT)
        if split is not None and row_split != split:
            continue
        out.append(
            AnnotatedImage(
                image, boxes, row_split, {k: v for k, v in row.items() if k not in ("image", "annotations", "split")}
            )
        )
    if not out:
        raise PairError(f"{path.name} has no images" + (f" in the {split!r} split" if split else ""))
    return out
