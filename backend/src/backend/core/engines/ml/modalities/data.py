"""What every supervised dataset reader shares: its error, the spec saved with a model, and the train/validation split.

Readers live beside their modality (`tabular/`, `image/`); `load_dataset` picks one through the modality registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MIN_ROWS = 4
# Beside the class folders of spectrogram images: the audio settings that made them (sample_rate, clip_seconds, n_mels)
AUDIO_SETTINGS_FILE = "audio.json"


class DataError(ValueError):
    """The data cannot be read, or does not fit the model."""


@dataclass
class DataSpec:
    """How raw inputs become tensors and outputs become predictions (saved as spec.json)."""

    kind: str  # tabular | image_folder
    task: str  # classification | regression
    input_name: str
    output_name: str
    classes: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    target: str = ""
    targets: list[str] = field(default_factory=list)  # every target column when there are several (else empty)
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)
    image_size: list[int] = field(default_factory=list)  # [C, H, W]
    audio: dict[str, float] = field(default_factory=dict)  # spectrogram settings when the images were audio clips


def split_indices(n: int, validation_split: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(validation, train) row indices; evaluation repeats this to score the held-out rows."""
    order = np.random.RandomState(seed).permutation(n)
    n_val = max(1, int(n * validation_split)) if validation_split > 0 else 0
    return order[:n_val], order[n_val:]


def load_dataset(
    path: Path, target: str, task: str, in_shape: list[int | None]
) -> tuple[np.ndarray, np.ndarray, DataSpec]:
    """Read a table or an image folder (images sized to ``in_shape`` ``[B, C, H, W]``) with the modality that accepts it."""
    from backend.core.engines.ml.modalities import MODALITIES

    for name in MODALITIES:
        modality = MODALITIES.get(name)
        if modality.accepts is not None and modality.load_dataset is not None and modality.accepts(path):
            loaded: tuple[np.ndarray, np.ndarray, DataSpec] = modality.load_dataset(path, target, task, in_shape)
            return loaded
    raise DataError(f"Dataset not found or not supported: {path} (CSV, Parquet, JSONL or an image folder)")
