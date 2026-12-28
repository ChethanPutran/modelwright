"""Sample frames from a video folder (``root/<class>/<clip>.<mp4|avi|mov|webm>``) into an image folder.

Each clip gives ``frames_per_clip`` evenly spaced frames, written as ``out/<class>/<clip>_f<k>.png``. The output is a
plain image folder, so the image reader and any image graph train on it unchanged: the model classifies single frames,
and a clip's prediction is the majority vote (or the mean of the class probabilities) over its frames.

Why frames and not a clip tensor or a mosaic: frame-level classification reuses the image path end to end, and the same
folder also feeds a temporal model. A graph with a ``[B, C, T, H, W]`` input (3D components, the ``small_3d_cnn``
template) reads it as clips of ``T`` evenly spaced frames (`image/data.load_clips`), for classes told apart by motion.

Frames of one clip are near duplicates, so the settings are written beside the class folders (``video.json``): the image
reader then groups frames by clip, training and evaluation hold out whole clips, and the model server can answer one
prediction per clip (the mean of its frames' class probabilities).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.data import VIDEO_SETTINGS_FILE, DataError, frame_groups
from backend.core.engines.ml.runtime.graph_runtime import clip_array

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".webm"}
MIN_CLASSES = 2  # classification needs two classes
FRAME_NAME_SEPARATOR = "__"  # joins sub-folder names of a clip, so clips in different sub-folders do not collide


def video_files(root: Path) -> list[tuple[Path, str]]:
    """Every clip under ``root/<class>/`` (sub-folders included) with its class, in a stable order."""
    items = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.rglob("*")):
            if f.is_file() and f.suffix.lower() in VIDEO_SUFFIXES:
                items.append((f, class_dir.name))
    return items


def frame_indices(total: int, count: int) -> list[int]:
    """``count`` evenly spaced frame numbers in ``[0, total)``; every frame when the clip is shorter."""
    if total <= count:
        return list(range(total))
    return sorted({int(i) for i in np.linspace(0, total - 1, count).round()})


def _count_frames(path: Path) -> int:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        # Some containers (webm, some avi) do not store the frame count; one packet per frame holds for video.
        return sum(1 for packet in container.demux(stream) if packet.size)


def read_frames(path: Path, count: int, size: int | None = None) -> list[Any]:
    """``count`` evenly spaced frames of a clip as RGB PIL images, of ``size`` x ``size`` when it is given."""
    import av

    try:
        wanted = set(frame_indices(_count_frames(path), count))
        frames = []
        if wanted:
            last = max(wanted)
            with av.open(str(path)) as container:
                for index, frame in enumerate(container.decode(video=0)):
                    if index in wanted:
                        image = frame.to_image().convert("RGB")
                        frames.append(image.resize((size, size)) if size else image)
                    if index >= last:
                        break
    except (av.FFmpegError, IndexError, OSError) as err:  # IndexError: the file has no video stream
        raise DataError(f"Cannot read video {path}: {err}") from err
    if not frames:
        raise DataError(f"Video {path} has no frames")
    return frames


def load_clip_pixels(root: Path, size: Sequence[int]) -> np.ndarray:
    """Every clip below ``root`` as ``[N, C, T, H, W]`` pixels in [0, 1], without classes: video files, or the frames of
    a featurized video folder."""
    if (root / VIDEO_SETTINGS_FILE).is_file():
        from backend.core.engines.ml.modalities.image.data import image_files

        files = sorted((f for f, _ in image_files(root)), key=lambda f: (f.parent, len(f.stem), f.stem))
        clips: dict[str, list[Path]] = {}
        for f, clip in zip(files, frame_groups(root, [f.relative_to(root).as_posix() for f in files]), strict=True):
            clips.setdefault(clip, []).append(f)
        sources: list[Any] = list(clips.values())
    else:
        sources = sorted(f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_SUFFIXES)
    if not sources:
        raise DataError(f"No videos ({', '.join(sorted(VIDEO_SUFFIXES))}) in {root}")
    x = np.empty((len(sources), *(int(v) for v in size)), dtype=np.float32)
    for i, source in enumerate(sources):
        frames = read_frames(source, int(size[1])) if isinstance(source, Path) else [_open_frame(f) for f in source]
        x[i] = clip_array(frames, size)
    return x


def _open_frame(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def _clip_name(path: Path, class_dir: Path) -> str:
    return FRAME_NAME_SEPARATOR.join(path.relative_to(class_dir).with_suffix("").parts)


def sample_frames(
    dataset_path: str,
    output_dir: Path,
    *,
    frames_per_clip: int = 8,
    frame_size: int = 112,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    if not root.is_dir():
        raise DataError(f"Video folder not found: {root} (a folder with one sub-folder of clips per class)")
    clips = video_files(root)
    if not clips:
        raise DataError(
            f"{root} has no videos: put clips ({', '.join(sorted(VIDEO_SUFFIXES))}) in one sub-folder per class"
        )
    classes = sorted({c for _, c in clips})
    if len(classes) < MIN_CLASSES:
        raise DataError(f"{root} needs at least two class folders with videos (found {len(classes)})")

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_per_class = dict.fromkeys(classes, 0)
    total = 0
    for i, (path, label) in enumerate(clips):
        report(5 + 90 * i / len(clips), f"Sampling frames from {path.name} ({i + 1}/{len(clips)})")
        class_out = output_dir / label
        class_out.mkdir(exist_ok=True)
        name = _clip_name(path, root / label)
        frames = read_frames(path, frames_per_clip, frame_size)
        for k, image in enumerate(frames):
            image.save(class_out / f"{name}_f{k}.png")
        written = len(frames)
        frames_per_class[label] += written
        total += written
    settings = {"frames_per_clip": frames_per_clip, "frame_size": frame_size}
    (output_dir / VIDEO_SETTINGS_FILE).write_text(json.dumps(settings), encoding="utf-8")
    logger.info("Sampled %d frames from %d clips into %s", total, len(clips), output_dir)
    report(95, f"Wrote {total} frames")
    return {
        "output_path": str(output_dir),
        "stats": {
            "clips": len(clips),
            "frames": total,
            "classes": classes,
            "frames_per_class": frames_per_class,
            "frames_per_clip": frames_per_clip,
            "frame_size": frame_size,
        },
    }
