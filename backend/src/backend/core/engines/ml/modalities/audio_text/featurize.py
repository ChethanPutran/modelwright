"""Clean an audio-text dataset (the featurize stage for the ``audio_text`` modality, D24); the rules are those of
``captioned.clean_media_pairs``. Clips are copied, not re-encoded or resampled."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.captioned import Layout, clean_media_pairs

from .data import AUDIO_DIR, AUDIO_SUFFIXES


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


LAYOUT = Layout("audio", AUDIO_DIR, "audio", "transcript", frozenset(AUDIO_SUFFIXES), probe)


def clean_pairs(
    dataset_path: str,
    output_dir: Path,
    *,
    max_audio_seconds: float = 30.0,
    max_transcript_chars: int = 1000,
    validation_split: float = 0.1,
    seed: int = 0,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    return clean_media_pairs(
        LAYOUT,
        dataset_path,
        output_dir,
        max_seconds=max_audio_seconds,
        max_text_chars=max_transcript_chars,
        validation_split=validation_split,
        seed=seed,
        report=report,
    )
