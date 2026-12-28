"""Simulated rain-radar clips of storms that grow or fade, for the guided project "Storm watch".

A fading storm is drawn like a growing one and played backwards, so both classes hold the same pictures and only their
order tells them apart. Simulated weather, not a forecast. Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import math
import random
import zipfile

from PIL import Image, ImageDraw

from backend.core.features.samples.mp4 import encode_mp4

STORM_CLASSES = ("fading", "growing")
STORMS_PER_CLASS = 240
SIDE = 64
FRAMES = 12
RAIN = ((1.0, (40, 120, 70)), (0.72, (90, 190, 80)), (0.46, (240, 210, 70)), (0.22, (225, 70, 50)))
GROUND = (16, 22, 36)


def storm_frames(rng: random.Random) -> list[Image.Image]:
    """One storm that grows while the wind carries it."""
    start = rng.uniform(5, 13)
    growth = rng.uniform(1.35, 1.9)
    angle, drift = rng.uniform(0, 2 * math.pi), rng.uniform(4, 16)
    middle_x, middle_y = rng.uniform(24, 40), rng.uniform(24, 40)
    cells = [(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0.6, 1.0)) for _ in range(4)]
    frames = []
    for n in range(FRAMES):
        done = n / (FRAMES - 1)
        size = start * growth**done
        x = middle_x + math.cos(angle) * drift * (done - 0.5)
        y = middle_y + math.sin(angle) * drift * (done - 0.5)
        image = Image.new("RGB", (SIDE, SIDE), GROUND)
        draw = ImageDraw.Draw(image)
        for scale, colour in RAIN:
            for dx, dy, cell in cells:
                r = size * cell * scale * rng.uniform(0.93, 1.07)
                cx, cy = x + dx * size, y + dy * size
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=colour)
        frames.append(image)
    return frames


def storms_zip(seed: int = 47) -> tuple[str, bytes]:
    """Clips ``storms/<fading|growing>/<n>.mp4``."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for kind in STORM_CLASSES:
            for i in range(STORMS_PER_CLASS):
                frames = storm_frames(rng)
                clip = encode_mp4(frames if kind == "growing" else frames[::-1], 400_000)
                archive.writestr(zipfile.ZipInfo(f"storms/{kind}/{i:03d}.mp4"), clip)  # a fixed date: the same bytes
    return "storm_clips.zip", buffer.getvalue()
