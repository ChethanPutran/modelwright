"""Audio files as other data types and the training programs see them: which suffixes count, and what a clip holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

WAV_SUFFIX = ".wav"
AUDIO_DIR = "audio"  # the folder of the clips in a dataset with a manifest
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def probe(path: Path) -> tuple[float, dict[str, Any]] | None:
    """``(seconds, {"sample_rate", "channels"})`` of a clip's first audio stream, None when it does not decode."""
    import av

    try:
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            facts = {
                "sample_rate": int(stream.codec_context.sample_rate),
                "channels": int(stream.codec_context.channels),
            }
            if container.duration:
                seconds = float(container.duration) / 1_000_000
            elif stream.duration and stream.time_base:
                seconds = float(stream.duration * stream.time_base)
            else:
                return None
    except (av.error.FFmpegError, IndexError, OSError, ValueError):
        return None
    return seconds, facts
