"""Fields drawn as pictures: a colour for each value, from blue (low) over white to red (high)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 192  # pixels
_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_COLOURS = np.array([[33, 60, 145], [110, 165, 220], [247, 247, 247], [240, 150, 105], [165, 20, 45]], dtype=np.float64)


def draw(field: np.ndarray, limit: float, folder: Path, name: str) -> str:
    """Save ``field`` (2D; values from ``-limit`` to ``limit``) as ``folder/name`` and return ``name``."""
    level = np.clip(np.nan_to_num(field) / max(limit, 1e-9) / 2 + 0.5, 0, 1)
    rgb = np.stack([np.interp(level, _STOPS, _COLOURS[:, k]) for k in range(3)], axis=-1).astype(np.uint8)
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).resize((SIDE, SIDE), Image.Resampling.NEAREST).save(path)
    return name
