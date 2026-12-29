"""Read a video-text dataset: ``videos/<name>`` plus ``manifest.jsonl``, one JSON object per (clip, caption) pair with
``video`` (path relative to the dataset folder) and ``caption``; ``split``, ``source``, ``license``, ``duration`` and
the like are optional. Same layout and rules as the image-text dataset (``image_text/data.py``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.image_text.data import DEFAULT_SPLIT, MANIFEST, PairError, image_file, read_rows
from backend.core.engines.ml.modalities.video.frames import VIDEO_SUFFIXES

VIDEOS_DIR = "videos"


@dataclass(frozen=True)
class VideoPair:
    video: Path  # an existing file inside the dataset folder
    caption: str
    split: str = DEFAULT_SPLIT
    extra: dict[str, Any] = field(default_factory=dict)  # source, license, duration, ...


def accepts(path: Path) -> bool:
    """True for a folder with ``manifest.jsonl`` and ``videos/``."""
    return path.is_dir() and (path / MANIFEST).is_file() and (path / VIDEOS_DIR).is_dir()


def read_pairs(path: Path, split: str | None = None) -> list[VideoPair]:
    """Every pair (of one ``split`` when given); a row with a missing or outside clip or an empty caption is an error:
    clean the dataset with the featurize stage first."""
    if not accepts(path):
        raise PairError(f"Not a video-text dataset: {path}")
    pairs = []
    for number, row in read_rows(path):
        video = image_file(path, row.get("video"))
        if video is None or video.suffix.lower() not in VIDEO_SUFFIXES:
            raise PairError(
                f"{MANIFEST} line {number}: video {row.get('video')!r} is missing, outside the dataset or not a video"
            )
        caption = row.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise PairError(f"{MANIFEST} line {number}: the caption is empty")
        row_split = str(row.get("split") or DEFAULT_SPLIT)
        if split is not None and row_split != split:
            continue
        pairs.append(
            VideoPair(
                video,
                caption.strip(),
                row_split,
                {k: v for k, v in row.items() if k not in ("video", "caption", "split")},
            )
        )
    if not pairs:
        raise PairError(f"{path.name} has no pairs" + (f" in the {split!r} split" if split else ""))
    return pairs
