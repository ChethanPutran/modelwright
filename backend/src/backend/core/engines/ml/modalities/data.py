"""What every supervised dataset reader shares: its error, the spec saved with a model, and the train/validation split.

Readers live beside their modality (`tabular/`, `image/`); `load_dataset` picks one through the modality registry.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MIN_ROWS = 4
# Beside the class folders of spectrogram images: the audio settings that made them (sample_rate, clip_seconds, n_mels)
AUDIO_SETTINGS_FILE = "audio.json"
# Beside the class folders of video frames (``<class>/<clip>_f<k>.png``): the settings that sampled them
VIDEO_SETTINGS_FILE = "video.json"
_FRAME_SUFFIX = re.compile(r"_f\d+$")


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
    video: dict[str, int] = field(default_factory=dict)  # frame sampling settings when the images are video frames
    text: dict[str, Any] = field(default_factory=dict)  # token length, padding id and tokenizer of a text model
    # The clip of every sample (video frames): the split keeps a clip's frames on one side. Not saved.
    groups: list[str] = field(default_factory=list)

    def saved(self) -> dict[str, Any]:
        """The spec as spec.json holds it (without the per-sample groups)."""
        out = asdict(self)
        out.pop("groups")
        return out


def split_seed(data_seed: int | None, seed: int) -> int:
    """The seed of the validation split: ``data_seed``, or the run's ``seed`` when it has none. Runs that share a data
    seed are evaluated on the same examples whatever their own seeds are."""
    return seed if data_seed is None else data_seed


def recorded_split_seed(trained: dict[str, Any]) -> int:
    """The split seed a trained model's metrics.json names; runs from before ``data_seed`` split with their seed."""
    return split_seed(trained.get("data_seed"), int(trained.get("seed", 0)))


def split_indices(
    n: int, validation_split: float, seed: int, groups: Sequence[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(validation, train) row indices; evaluation repeats this to score the held-out rows. With ``groups`` (a clip
    per sample), whole groups are held out, so near-duplicate frames of one clip never sit on both sides."""
    if not groups:
        order = np.random.RandomState(seed).permutation(n)
        n_val = max(1, int(n * validation_split)) if validation_split > 0 else 0
        return order[:n_val], order[n_val:]
    names = sorted(set(groups))
    order = np.random.RandomState(seed).permutation(len(names))
    n_val = max(1, int(len(names) * validation_split)) if validation_split > 0 else 0
    held = {names[i] for i in order[:n_val]}
    rows = np.arange(n)
    in_val = np.array([g in held for g in groups], dtype=bool)
    return rows[in_val], rows[~in_val]


def frame_groups(root: Path, files: Sequence[str]) -> list[str]:
    """The clip of each frame (``<class>/<clip>``, from ``<class>/<clip>_f<k>.png`` relative to ``root``), or [] when
    ``root`` is not a folder of video frames."""
    if not (root / VIDEO_SETTINGS_FILE).is_file():
        return []
    return [_FRAME_SUFFIX.sub("", f.rsplit(".", 1)[0]) for f in files]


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


def labelled_records(path: str | Path, target: str) -> list[dict[str, Any]]:
    """The records of a dataset. A folder with sub-folders whose files are not such a dataset is offered to the
    modalities that read one (``Modality.read_records``), as one sub-folder of graph files per class."""
    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.engines.ml.runtime.records import CorpusError, load_records
    from backend.core.platform.first_party import install_hint, provider

    root = Path(path)
    folders = root.is_dir() and any(d.is_dir() for d in root.iterdir())
    records: list[dict[str, Any]] | None = None
    failure: CorpusError | None = None
    try:
        records = load_records(path)
        if not folders or (records and target in records[0]):
            return records
    except CorpusError as exc:
        if not folders:
            raise
        failure = exc
    for modality in map(MODALITIES.get, MODALITIES):
        found = modality.read_records(root, target) if modality.read_records else None
        if found is not None:
            return found
    plugin = provider("modality", "graph")
    if plugin is not None and "graph" not in MODALITIES and (not records or "edges" in records[0]):
        problem = failure or f"No record in {path} has the field '{target}'"
        raise CorpusError(f"{problem}. If it is a folder of graph files, {install_hint(plugin)}") from failure
    if records is not None:
        return records
    raise failure or CorpusError(f"No records found in {path}")
