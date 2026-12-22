"""Read an image-text dataset: ``images/<name>`` plus ``manifest.jsonl``, one JSON object per (image, caption) pair
with ``image`` (path relative to the dataset folder) and ``caption``; ``split``, ``source``, ``license``, ``width`` and
``height`` are optional. See D24 §3."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.data import DataError

IMAGES_DIR = "images"
MANIFEST = "manifest.jsonl"
DEFAULT_SPLIT = "train"


class PairError(DataError):
    """The image-text dataset is malformed."""


@dataclass(frozen=True)
class Pair:
    image: Path  # an existing file inside the dataset folder
    caption: str
    split: str = DEFAULT_SPLIT
    extra: dict[str, Any] = field(default_factory=dict)  # source, license, width, height


def accepts(path: Path) -> bool:
    """True for a folder with ``manifest.jsonl`` and ``images/`` (what the Hub import and the scraper write)."""
    return path.is_dir() and (path / MANIFEST).is_file() and (path / IMAGES_DIR).is_dir()


def read_rows(path: Path, name: str = MANIFEST) -> Iterator[tuple[int, dict[str, Any]]]:
    """``(line number, row)`` of every line of the manifest ``name``; a line that is not a JSON object raises
    ``PairError``."""
    manifest = path / name
    if not manifest.is_file():
        raise PairError(f"{path} has no {name} (an image-text dataset is images/ plus {MANIFEST})")
    with manifest.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise PairError(f"{name} line {number} is not JSON ({exc})") from exc
            if not isinstance(row, dict):
                raise PairError(f"{name} line {number} is not a JSON object")
            yield number, row


def image_file(root: Path, relative: Any) -> Path | None:
    """The image file ``relative`` names, or None when it is not a string, leaves ``root`` or does not exist."""
    if not isinstance(relative, str) or not relative:
        return None
    base = root.resolve()
    target = (root / relative).resolve()
    return target if target.is_relative_to(base) and target.is_file() else None


def read_pairs(path: Path, split: str | None = None) -> list[Pair]:
    """Every pair of the dataset (of one ``split`` when given). A row without a readable image path or a caption, or
    whose image is missing or outside the folder, is an error: clean the dataset with the featurize stage first."""
    if not accepts(path):
        raise PairError(f"Not an image-text dataset: {path}")
    pairs = []
    for number, row in read_rows(path):
        image = image_file(path, row.get("image"))
        if image is None:
            raise PairError(f"{MANIFEST} line {number}: image {row.get('image')!r} is missing or outside the dataset")
        caption = row.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise PairError(f"{MANIFEST} line {number}: the caption is empty")
        row_split = str(row.get("split") or DEFAULT_SPLIT)
        if split is not None and row_split != split:
            continue
        extra = {k: v for k, v in row.items() if k not in ("image", "caption", "split")}
        pairs.append(Pair(image, caption.strip(), row_split, extra))
    if not pairs:
        raise PairError(f"{path.name} has no pairs" + (f" in the {split!r} split" if split else ""))
    return pairs
