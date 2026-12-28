"""The audio data type.

The featurize stage writes one single-channel PNG log-mel spectrogram per clip, keeping the class folders
(``out/<class>/<clip>.png``). An image folder rather than a table of pooled mel features, because:

- the spectrogram keeps the time axis, so a convolutional graph (the Small CNN or ResNet templates) can learn when a
  sound happens, which a mean/std over frames throws away;
- the image reader (`image/data.py`) already loads class folders, resizes them to the graph input and records the
  classes, so training, evaluation and the graph model server need no audio code.

An 8-bit PNG keeps about 0.3 dB of resolution over the 80 dB range, well below what a classifier needs. The settings
are written beside the class folders (``audio.json``); the image reader copies them into the model's spec, so a deployed
model also takes raw WAV clips on ``/predict`` and turns them into spectrograms with `mel.clip_image`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.audio.files import WAV_SUFFIX
from backend.core.engines.ml.modalities.audio.mel import AudioError, clip_image
from backend.core.engines.ml.modalities.data import AUDIO_SETTINGS_FILE, DataError
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

MIN_CLASSES = 2
LISTED_FILES = 3  # offending files named in the error; the rest are counted


def audio_files(root: Path) -> list[tuple[Path, str]]:
    """(clip, class) pairs under ``root/<class>/``; every file there must be a WAV file (hidden files are skipped)."""
    if not root.is_dir():
        raise DataError(f"Audio folder not found: {root} (expected root/<class>/<clip>.wav)")
    items: list[tuple[Path, str]] = []
    others: list[str] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(p for p in class_dir.rglob("*") if p.is_file() and not p.name.startswith(".")):
            if f.suffix.lower() == WAV_SUFFIX:
                items.append((f, class_dir.name))
            else:
                others.append(str(f.relative_to(root)))
    if others:
        rest = len(others) - LISTED_FILES
        listed = ", ".join(others[:LISTED_FILES]) + (f" and {rest} more" if rest > 0 else "")
        raise DataError(f"Only WAV clips are read; convert or remove {listed}")
    classes = {c for _, c in items}
    if not items:
        raise DataError(f"{root} has no WAV clips (expected root/<class>/<clip>.wav)")
    if len(classes) < MIN_CLASSES:
        raise DataError(f"{root} needs at least {MIN_CLASSES} class folders with WAV clips (found {len(classes)})")
    return items


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for audio: a log-mel spectrogram image per clip (see the module docstring)."""
    from PIL import Image

    report = report or (lambda p, m: None)
    root = Path(dataset_path)
    items = audio_files(root)
    counts: dict[str, int] = {}
    shape: tuple[int, ...] = ()
    for i, (clip, label) in enumerate(items):
        try:
            pixels = clip_image(clip, config.sample_rate, config.clip_seconds, config.n_mels)
        except AudioError as err:
            raise DataError(str(err)) from err
        target = (output_dir / label / clip.relative_to(root / label)).with_suffix(".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(target)  # 2-D uint8: a grayscale ("L") image
        counts[label] = counts.get(label, 0) + 1
        shape = pixels.shape
        report(5 + 90 * (i + 1) / len(items), f"Spectrogram {i + 1}/{len(items)}")
    n_mels, frames = shape
    settings = {"sample_rate": config.sample_rate, "clip_seconds": config.clip_seconds, "n_mels": config.n_mels}
    (output_dir / AUDIO_SETTINGS_FILE).write_text(json.dumps(settings), encoding="utf-8")
    return {
        "output_path": str(output_dir),
        "stats": {
            "clips": len(items),
            "classes": counts,
            "sample_rate": config.sample_rate,
            "clip_seconds": config.clip_seconds,
            "n_mels": n_mels,
            "frames": frames,
            "image_size": [1, n_mels, frames],
        },
        "summary": f"{len(items)} clips in {len(counts)} classes as {n_mels} × {frames} log-mel spectrograms",
    }


AUDIO = Modality(name="audio", label="Audio", featurize=featurize)
