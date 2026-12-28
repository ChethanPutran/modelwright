"""Simulated galaxies for the guided project "Galaxy painter": soft pictures a small generator can learn in minutes."""

from __future__ import annotations

import io
import math
import zipfile

import numpy as np
from PIL import Image

GALAXY_KINDS = ("spiral", "elliptical")
GALAXIES_PER_KIND = 400
GALAXY_SIDE = 32
SKY = 0.03  # brightness of the empty sky
STRETCH = 0.7
SPIRAL_CORE = np.array([1.0, 0.85, 0.6])  # old yellow stars in the middle
SPIRAL_ARMS = np.array([0.55, 0.7, 1.0])  # young blue stars in the arms
ELLIPTICAL = np.array([1.0, 0.8, 0.55])


def _galaxy(kind: str, rng: np.random.Generator) -> np.ndarray:
    """One picture [side, side, 3] in 0..1: a galaxy of random size, tilt and direction, near the middle."""
    axis = (np.arange(GALAXY_SIDE) - (GALAXY_SIDE - 1) / 2) / (GALAXY_SIDE / 2)
    x, y = np.meshgrid(axis - rng.uniform(-0.05, 0.05), axis - rng.uniform(-0.05, 0.05))
    turn, tilt = rng.uniform(0, math.pi), rng.uniform(0.7, 1.0)
    across, along = x * math.cos(turn) + y * math.sin(turn), (y * math.cos(turn) - x * math.sin(turn)) / tilt
    radius = np.hypot(across, along)
    if kind == "elliptical":
        light = np.exp(-radius / rng.uniform(0.16, 0.3))[..., None] * ELLIPTICAL * 1.3
    else:
        size, winding = rng.uniform(0.38, 0.46), rng.uniform(2.0, 2.4)
        angle = np.arctan2(along, across) - winding * np.log(radius + 0.12)
        arms = np.exp(-radius / size) * (0.5 + 0.5 * np.cos(2 * angle)) ** 1.5  # two arms
        core = np.exp(-((radius / 0.16) ** 2))
        light = 1.8 * arms[..., None] * SPIRAL_ARMS + core[..., None] * SPIRAL_CORE
    noise = rng.normal(0, 0.012, (GALAXY_SIDE, GALAXY_SIDE, 3))
    # Stretched like an astronomer's picture, so that the faint arms show.
    picture: np.ndarray = np.clip(SKY + np.clip(light, 0, 1) ** STRETCH + noise, 0, 1)
    return picture


def galaxies_zip(seed: int = 11) -> tuple[str, bytes]:
    """An image folder ``galaxies/<spiral|elliptical>/<n>.png``."""
    rng = np.random.default_rng(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for kind in GALAXY_KINDS:
            for i in range(GALAXIES_PER_KIND):
                png = io.BytesIO()
                Image.fromarray((_galaxy(kind, rng) * 255).round().astype(np.uint8)).save(png, format="PNG")
                archive.writestr(zipfile.ZipInfo(f"galaxies/{kind}/{i:03d}.png"), png.getvalue(), zipfile.ZIP_DEFLATED)
    return "galaxies.zip", buffer.getvalue()
