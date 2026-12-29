"""Read an audio-text dataset: ``audio/<name>`` plus ``manifest.jsonl``, one JSON object per (clip, transcript) pair
with ``audio`` (path relative to the dataset folder) and ``transcript``; ``split``, ``source``, ``license``,
``language`` and the like are optional. Same layout and rules as the video-text dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.audio.files import AUDIO_DIR, AUDIO_SUFFIXES
from backend.core.engines.ml.modalities.image_text.data import DEFAULT_SPLIT, MANIFEST, PairError, image_file, read_rows


@dataclass(frozen=True)
class AudioPair:
    audio: Path  # an existing file inside the dataset folder
    transcript: str
    split: str = DEFAULT_SPLIT
    extra: dict[str, Any] = field(default_factory=dict)  # source, license, language, duration, ...


def accepts(path: Path) -> bool:
    """True for a folder with ``manifest.jsonl`` and ``audio/``."""
    return path.is_dir() and (path / MANIFEST).is_file() and (path / AUDIO_DIR).is_dir()


def read_pairs(path: Path, split: str | None = None) -> list[AudioPair]:
    """Every pair (of one ``split`` when given); a row with a missing or outside clip or an empty transcript is an
    error: clean the dataset with the featurize stage first."""
    if not accepts(path):
        raise PairError(f"Not an audio-text dataset: {path}")
    pairs = []
    for number, row in read_rows(path):
        audio = image_file(path, row.get("audio"))
        if audio is None or audio.suffix.lower() not in AUDIO_SUFFIXES:
            raise PairError(
                f"{MANIFEST} line {number}: audio {row.get('audio')!r} is missing, outside the dataset or not audio"
            )
        transcript = row.get("transcript")
        if not isinstance(transcript, str) or not transcript.strip():
            raise PairError(f"{MANIFEST} line {number}: the transcript is empty")
        row_split = str(row.get("split") or DEFAULT_SPLIT)
        if split is not None and row_split != split:
            continue
        extra = {k: v for k, v in row.items() if k not in ("audio", "transcript", "split")}
        pairs.append(AudioPair(audio, transcript.strip(), row_split, extra))
    if not pairs:
        raise PairError(f"{path.name} has no pairs" + (f" in the {split!r} split" if split else ""))
    return pairs
