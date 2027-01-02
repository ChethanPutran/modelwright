"""Read clips: evenly spaced frames of a video file, and a folder of clips (or of the frames the ``modelwright-video``
plugin sampled from them) as one array. Trained models and the training programs use these; the featurize stage for video
is the plugin's."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.modalities.data import VIDEO_SETTINGS_FILE, DataError, frame_groups
from backend.core.engines.ml.modalities.lazy import stack
from backend.core.engines.ml.runtime.graph_runtime import clip_array

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".webm"}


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


def load_clip_pixels(root: Path, size: Sequence[int], signed: bool = False) -> Any:
    """Every clip below ``root`` as ``[N, C, T, H, W]`` pixels in [0, 1], without classes: video files, or the frames of
    a featurized video folder. ``signed`` scales them to [-1, 1]."""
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

    def read(i: int) -> np.ndarray:
        source = sources[i]
        frames = read_frames(source, int(size[1])) if isinstance(source, Path) else [_open_frame(f) for f in source]
        pixels = clip_array(frames, size)
        return pixels * 2.0 - 1.0 if signed else pixels

    return stack(len(sources), [int(v) for v in size], read)


def _open_frame(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")
