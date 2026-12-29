"""Clean a video-text dataset (the featurize stage for the ``video_text`` modality, D24); the rules are those of
``captioned.clean_media_pairs``. Clips are copied, not re-encoded."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.captioned import Layout, clean_media_pairs
from backend.core.engines.ml.modalities.video.frames import VIDEO_SUFFIXES
from modelwright_video.video_text.data import VIDEOS_DIR


def probe(path: Path) -> tuple[float, dict[str, Any]] | None:
    """``(seconds, {"width", "height"})`` of a clip's first video stream, None when it does not decode."""
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            facts = {"width": int(stream.codec_context.width), "height": int(stream.codec_context.height)}
            if container.duration:
                seconds = float(container.duration) / 1_000_000
            elif stream.duration and stream.time_base:
                seconds = float(stream.duration * stream.time_base)
            else:
                seconds = float(sum(1 for p in container.demux(stream) if p.size)) / float(stream.average_rate or 1)
    except (av.error.FFmpegError, IndexError, OSError, ValueError):
        return None
    return seconds, facts


LAYOUT = Layout("video", VIDEOS_DIR, "video", "caption", frozenset(VIDEO_SUFFIXES), probe)


def clean_pairs(
    dataset_path: str,
    output_dir: Path,
    *,
    max_video_seconds: float = 30.0,
    max_caption_chars: int = 500,
    validation_split: float = 0.1,
    seed: int = 0,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    return clean_media_pairs(
        LAYOUT,
        dataset_path,
        output_dir,
        max_seconds=max_video_seconds,
        max_text_chars=max_caption_chars,
        validation_split=validation_split,
        seed=seed,
        report=report,
    )
