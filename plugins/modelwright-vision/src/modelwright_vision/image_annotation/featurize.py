"""Clean an image-annotation dataset (the featurize stage for the ``image_annotation`` modality).

Rows whose image is missing, outside the folder or does not decode are dropped; a second row for an image already
kept is dropped as a duplicate. Boxes with an empty label or a bbox that is not four finite numbers with a positive
size are dropped, the others are clipped to the image (a box with under one pixel left is dropped). Images over
``max_image_side`` are scaled down and their boxes scaled with them. An image left with no box stays, as a negative
example. Images are stored under their content hash; a row without a split gets one by image from
``validation_split`` and ``seed``. The output has the same layout.
"""

from __future__ import annotations

import io
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.image_text.data import IMAGES_DIR, PairError, image_file
from backend.core.engines.ml.modalities.image_text.featurize import split_of, store_image
from modelwright_vision.image_annotation.data import ANNOTATIONS, accepts, parse_box, read_rows

MIN_BOX_PIXELS = 1.0
REPORT_EVERY = 200


def _size(path: Path) -> tuple[int, int] | None:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(path.read_bytes())) as img:
            return img.size
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def clean_annotations(
    dataset_path: str,
    output_dir: Path,
    *,
    max_image_side: int = 512,
    validation_split: float = 0.1,
    seed: int = 0,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    if not accepts(root):
        raise PairError(f"Not an image-annotation dataset: {root} (a folder with {IMAGES_DIR}/ and {ANNOTATIONS})")
    rows = read_rows(root)
    images = output_dir / IMAGES_DIR
    images.mkdir(parents=True, exist_ok=True)
    dropped: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    kept: set[str] = set()
    boxes_total = negatives = 0
    report(2, f"Cleaning {len(rows)} images")
    with (output_dir / ANNOTATIONS).open("w", encoding="utf-8") as out:
        for done, (_, row) in enumerate(rows, start=1):
            if done % REPORT_EVERY == 0:
                report(2 + 96 * done / len(rows), f"Cleaned {done:,}/{len(rows):,} images")
            source = image_file(root, row.get("image"))
            if source is None:
                dropped["missing_image"] += 1
                continue
            original = _size(source)
            stored = store_image(source, images, max_image_side) if original else None
            if original is None or stored is None:
                dropped["undecodable_image"] += 1
                continue
            name, width, height = stored
            if name in kept:
                dropped["duplicate_image"] += 1
                continue
            sx, sy = width / original[0], height / original[1]
            cleaned = []
            raw_boxes = row.get("annotations")
            for raw in raw_boxes if isinstance(raw_boxes, list) else []:
                box = parse_box(raw)
                if box is None:
                    dropped["invalid_box"] += 1
                    continue
                x0, y0 = max(box.x * sx, 0.0), max(box.y * sy, 0.0)
                x1, y1 = min((box.x + box.width) * sx, float(width)), min((box.y + box.height) * sy, float(height))
                if x1 - x0 < MIN_BOX_PIXELS or y1 - y0 < MIN_BOX_PIXELS:
                    dropped["box_outside_image"] += 1
                    continue
                cleaned.append(
                    {"label": box.label, "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]}
                )
                classes[box.label] += 1
            split = str(row.get("split") or "") or split_of(name, validation_split, seed)
            extra = {k: v for k, v in row.items() if k not in ("image", "annotations", "split", "width", "height")}
            out.write(
                json.dumps(
                    {
                        "image": f"{IMAGES_DIR}/{name}",
                        "annotations": cleaned,
                        "split": split,
                        **extra,
                        "width": width,
                        "height": height,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            kept.add(name)
            splits[split] += 1
            boxes_total += len(cleaned)
            negatives += not cleaned
    if not kept:
        raise PairError(f"No usable images in {root.name}: {dict(dropped) or 'the annotation file is empty'}")
    report(100, "Done")
    lost = sum(dropped.values())
    return {
        "output_path": str(output_dir),
        "stats": {
            "images": len(kept),
            "boxes": boxes_total,
            "negatives": negatives,
            "classes": dict(sorted(classes.items())),
            "splits": dict(splits),
            "dropped": dict(dropped),
            "max_image_side": max_image_side,
        },
        "summary": f"{len(kept)} images with {boxes_total} boxes in {len(classes)} classes"
        + (f", {lost} rows or boxes dropped" if lost else ""),
    }
