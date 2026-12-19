"""Input statistics of a graph model: the reference written at training time and the recorder in the model server.

Standalone on purpose, like ``graph_runtime.py``: it imports only numpy (and Pillow for image sizes), never
``backend``. The deployment image copies this file next to its server, so the training reference and the server's
counts are computed by the same code (ISS-0167).

- **Reference** (``input_reference.json`` in the model folder, written by the Model Studio trainer): per input feature,
  ``BINS`` fixed bins (inner edges at the training data's quantiles) with the training data's counts, and a random
  sample of the model's input vectors (``SAMPLE_SIZE`` rows).
- **Features**: tabular models use each column as the model sees it (standardised like training); image models use
  brightness (mean pixel), contrast (pixel standard deviation), width and height (of the image as sent).
- **Vectors** (for the MMD test): the standardised row of a tabular model; per-channel mean and standard deviation of
  an image.
- **Recorder** (the server): cumulative per-feature bin counts and the most recent ``SAMPLE_SIZE`` vectors, served in
  ``GET /metrics`` as ``input_hist`` and ``input_sample``.
- ``mmd``: the squared maximum mean discrepancy of two vector samples (RBF kernel, median-distance bandwidth); the
  platform scores a server's recent vectors against the reference sample with it.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REFERENCE_FILE = "input_reference.json"
REFERENCE_FORMAT = 1
BINS = 10
SAMPLE_SIZE = 200
VECTOR_DECIMALS = 5
IMAGE_FEATURES = ("brightness", "contrast", "width", "height")
MIN_MMD_ROWS = 2


def edges_of(values: np.ndarray, bins: int = BINS) -> list[float]:
    """Inner bin edges at the quantiles of ``values`` (repeated edges merged: a constant feature has one)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    inner = np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1])
    return [float(v) for v in np.unique(inner)]


def counts_of(values: np.ndarray, edges: Sequence[float]) -> list[int]:
    """How many ``values`` fall in each of the ``len(edges) + 1`` bins (non-finite values are skipped)."""
    finite = values[np.isfinite(values)]
    slots = np.searchsorted(np.asarray(edges, dtype=np.float64), finite, side="right")
    return [int(n) for n in np.bincount(slots, minlength=len(edges) + 1)]


def tabular_features(x: np.ndarray, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Columns of a ``[N, F]`` array, by feature name."""
    return {name: x[:, i].astype(np.float64) for i, name in enumerate(names) if i < x.shape[1]}


def image_features(arr: np.ndarray, sizes: Sequence[tuple[int, int]] | None = None) -> dict[str, np.ndarray]:
    """Brightness and contrast of ``[N, C, H, W]`` images in ``[0, 1]``; width and height when ``sizes`` are given."""
    flat = arr.reshape(len(arr), -1).astype(np.float64)
    out = {"brightness": flat.mean(axis=1), "contrast": flat.std(axis=1)}
    if sizes:
        out["width"] = np.asarray([w for w, _ in sizes], dtype=np.float64)
        out["height"] = np.asarray([h for _, h in sizes], dtype=np.float64)
    return out


def image_vectors(arr: np.ndarray) -> np.ndarray:
    """Per-channel mean and standard deviation of ``[N, C, H, W]`` images: ``[N, 2C]``."""
    per_channel = arr.reshape(arr.shape[0], arr.shape[1], -1).astype(np.float64)
    return np.concatenate([per_channel.mean(axis=2), per_channel.std(axis=2)], axis=1)


def image_sizes(paths: Sequence[Path]) -> list[tuple[int, int]]:
    """(width, height) of image files, read from their headers; unreadable files are skipped."""
    from PIL import Image

    sizes = []
    for path in paths:
        try:
            with Image.open(path) as img:
                sizes.append((int(img.size[0]), int(img.size[1])))
        except OSError:
            continue
    return sizes


def build_reference(
    kind: str, features: Mapping[str, np.ndarray], vectors: np.ndarray, seed: int = 0
) -> dict[str, Any]:
    """The reference document of a model's training inputs."""
    bins = {name: edges_of(values) for name, values in features.items()}
    rng = np.random.RandomState(seed)
    take = rng.permutation(len(vectors))[:SAMPLE_SIZE]
    return {
        "format": REFERENCE_FORMAT,
        "kind": kind,
        "bins": bins,
        "counts": {name: counts_of(values, bins[name]) for name, values in features.items()},
        "sample": np.round(vectors[take].astype(np.float64), VECTOR_DECIMALS).tolist(),
    }


def write_reference(model_dir: str | Path, reference: Mapping[str, Any]) -> Path:
    path = Path(model_dir) / REFERENCE_FILE
    path.write_text(json.dumps(reference), encoding="utf-8")
    return path


def read_reference(model_dir: str | Path) -> dict[str, Any] | None:
    """The model's reference, or None (no file: an older model, a language model, or not a folder)."""
    path = Path(model_dir) / REFERENCE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != REFERENCE_FORMAT:
        return None
    return data


class Recorder:
    """Cumulative bin counts and recent input vectors of a model server (thread-safe)."""

    def __init__(self, reference: Mapping[str, Any]) -> None:
        self.lock = threading.Lock()
        self.bins: dict[str, list[float]] = {k: list(v) for k, v in (reference.get("bins") or {}).items()}
        self.hist: dict[str, list[int]] = {k: [0] * (len(v) + 1) for k, v in self.bins.items()}
        self.recent: deque[list[float]] = deque(maxlen=SAMPLE_SIZE)
        self.seen = 0

    @classmethod
    def load(cls, model_dir: str | Path) -> Recorder | None:
        reference = read_reference(model_dir)
        return cls(reference) if reference else None

    def observe(self, features: Mapping[str, np.ndarray], vectors: np.ndarray) -> None:
        with self.lock:
            for name, values in features.items():
                if name in self.bins:
                    for i, n in enumerate(counts_of(values, self.bins[name])):
                        self.hist[name][i] += n
            for row in np.round(vectors.astype(np.float64), VECTOR_DECIMALS).tolist():
                self.recent.append(row)
            self.seen += len(vectors)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "input_hist": {k: list(v) for k, v in self.hist.items()},
                "input_sample": list(self.recent),
                "inputs_seen": self.seen,
            }


def mmd(x: np.ndarray, y: np.ndarray) -> float:
    """Squared maximum mean discrepancy (biased estimate) of two ``[N, D]`` samples with an RBF kernel.

    The bandwidth is the median pairwise distance of the pooled sample (the usual heuristic), so the score does not
    depend on the features' scale. 0 means the samples look alike; it grows as they separate (at most 2)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < MIN_MMD_ROWS or len(y) < MIN_MMD_ROWS or x.shape[1:] != y.shape[1:]:
        raise ValueError("MMD needs two samples of at least two vectors of the same length")
    pooled = np.concatenate([x, y])
    sq = np.sum(pooled**2, axis=1)
    dist2 = np.maximum(sq[:, None] + sq[None, :] - 2 * pooled @ pooled.T, 0.0)
    off_diagonal = dist2[~np.eye(len(pooled), dtype=bool)]
    median = float(np.median(off_diagonal)) if off_diagonal.size else 0.0
    kernel = np.exp(-dist2 / (median if median > 0 else 1.0))
    n = len(x)
    kxx, kyy, kxy = kernel[:n, :n], kernel[n:, n:], kernel[:n, n:]
    return float(max(0.0, kxx.mean() + kyy.mean() - 2 * kxy.mean()))
