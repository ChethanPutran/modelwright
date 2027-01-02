"""Read an image folder (``root/<class>/<image>``) into arrays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.core.engines.ml.modalities.data import (
    AUDIO_SETTINGS_FILE,
    VIDEO_SETTINGS_FILE,
    DataError,
    DataSpec,
    frame_groups,
)
from backend.core.engines.ml.modalities.lazy import stack
from backend.core.engines.ml.runtime import graph_runtime

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


def image_files(root: Path) -> list[tuple[Path, str]]:
    items = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.rglob("*")):
            if f.suffix.lower() in IMAGE_SUFFIXES:
                items.append((f, class_dir.name))
    return items


def load_images(root: Path, size: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    from PIL import Image

    channels, height, width = size
    if channels not in (1, 3):
        raise DataError(f"Image graphs need 1 or 3 input channels, the graph input has {channels}")
    items = image_files(root)
    classes = sorted({c for _, c in items})
    if len(classes) < 2:  # noqa: PLR2004 (classification needs two classes)
        raise DataError(f"{root} needs at least two class folders with images (found {len(classes)})")
    index = {c: i for i, c in enumerate(classes)}

    def read(i: int) -> np.ndarray:
        with Image.open(items[i][0]) as img:
            return graph_runtime.image_array(img, size)

    x = stack(len(items), size, read)
    y = np.array([index[c] for _, c in items], dtype=np.int64)
    spec = DataSpec(
        kind="image_folder",
        task="classification",
        input_name="",
        output_name="",
        classes=classes,
        image_size=[channels, height, width],
    )
    if (settings := root / AUDIO_SETTINGS_FILE).is_file():  # spectrograms of audio clips (audio/modality.py)
        spec.audio = json.loads(settings.read_text(encoding="utf-8"))
    if (settings := root / VIDEO_SETTINGS_FILE).is_file():  # frames of video clips (video/frames.py): split by clip
        spec.video = json.loads(settings.read_text(encoding="utf-8"))
        spec.groups = frame_groups(root, [f.relative_to(root).as_posix() for f, _ in items])
    return x, y, spec


def load_clips(root: Path, size: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    """A folder of video frames (featurized video, ``video.json``) as ``[N, C, T, H, W]`` clips: ``T`` evenly spaced
    frames of each clip (`graph_runtime.clip_frame_indices`), for graphs with 3D components."""
    from PIL import Image

    channels, frames, height, width = size
    if not (settings := root / VIDEO_SETTINGS_FILE).is_file():
        raise DataError(
            f"A [B, C, T, H, W] graph input reads clips of video frames; {root} is not a featurized video folder "
            "(featurize the videos first, or give the graph a [B, C, H, W] input)"
        )
    if channels not in (1, 3):
        raise DataError(f"Clip graphs need 1 or 3 input channels, the graph input has {channels}")
    items = image_files(root)
    clips: dict[str, list[tuple[Path, str]]] = {}
    for (f, label), clip in zip(items, frame_groups(root, [f.relative_to(root).as_posix() for f, _ in items]), strict=True):
        clips.setdefault(clip, []).append((f, label))
    classes = sorted({c for _, c in items})
    if len(classes) < 2:  # noqa: PLR2004 (classification needs two classes)
        raise DataError(f"{root} needs at least two class folders with clips (found {len(classes)})")
    index = {c: i for i, c in enumerate(classes)}
    ordered = list(clips.values())
    for members in ordered:
        members.sort(key=lambda m: int(m[0].stem.rsplit("_f", 1)[1]))  # frame order, f2 before f10

    def read(i: int) -> np.ndarray:
        out = np.empty((channels, frames, height, width), dtype=np.float32)
        for t, j in enumerate(graph_runtime.clip_frame_indices(len(ordered[i]), frames)):
            with Image.open(ordered[i][j][0]) as img:
                out[:, t] = graph_runtime.image_array(img, (channels, height, width))
        return out

    x = stack(len(ordered), size, read)
    y = np.array([index[members[0][1]] for members in ordered], dtype=np.int64)
    spec = DataSpec(
        kind="video_clips",
        task="classification",
        input_name="",
        output_name="",
        classes=classes,
        image_size=[channels, frames, height, width],
        video=json.loads(settings.read_text(encoding="utf-8")),
    )
    return x, y, spec


def load_dataset(
    path: Path, target: str, task: str, in_shape: list[int | None]
) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    if len(in_shape) == 5 and all(d is not None for d in in_shape[1:]):  # noqa: PLR2004 ([B, C, T, H, W]: clips)
        return load_clips(path, tuple(int(d) for d in in_shape[1:]))  # type: ignore[arg-type]
    if len(in_shape) != 4 or any(d is None for d in in_shape[1:]):  # noqa: PLR2004 ([B, C, H, W])
        raise DataError(
            f"An image folder needs a graph input of [B, C, H, W] (or [B, C, T, H, W] for video clips); it is {in_shape}"
        )
    return load_images(path, (int(in_shape[1]), int(in_shape[2]), int(in_shape[3])))  # type: ignore[arg-type]


def accepts(path: Path) -> bool:
    """Any folder except an image-text dataset (``images/`` plus ``manifest.jsonl``), which has no class folders."""
    return path.is_dir() and not (path / "manifest.jsonl").is_file()
