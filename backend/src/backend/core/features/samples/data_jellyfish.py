"""Simulated clips of jellyfish that swim up through dark water, for the guided project "Deep-sea film".

One stroke of the bell fills a clip: it squeezes, pushes the animal up, and opens again. Drawings, not real footage.
Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import math
import random
import zipfile

from PIL import Image, ImageDraw

from backend.core.features.samples.mp4 import encode_mp4

JELLYFISH = 480
SIDE = 32
FRAMES = 8
SCALE = 4  # drawn larger and shrunk, for smooth edges
COLOURS = {"pink": (240, 120, 190), "blue": (120, 200, 250), "orange": (250, 170, 90), "purple": (170, 140, 250)}
SURFACE, DEPTH = (10, 44, 92), (3, 10, 34)
TENTACLES = 5


def _water() -> Image.Image:
    column = Image.new("RGB", (1, SIDE * SCALE))
    for y in range(SIDE * SCALE):
        part = y / (SIDE * SCALE - 1)
        column.putpixel((0, y), tuple(round(a + (b - a) * part) for a, b in zip(SURFACE, DEPTH, strict=True)))
    return column.resize((SIDE * SCALE, SIDE * SCALE))


def jellyfish_frames(rng: random.Random) -> tuple[str, list[Image.Image]]:
    """One jellyfish during one stroke, from any moment of it, and the name of its colour."""
    name = rng.choice(list(COLOURS))
    colour = COLOURS[name]
    size = rng.uniform(6.5, 9.0)
    x, y = rng.uniform(11, 21), rng.uniform(15, 20)
    drift, climb, phase = rng.uniform(-3, 3), rng.uniform(5, 8), rng.uniform(0, 1)
    water = _water()
    frames = []
    for n in range(FRAMES):
        done = n / FRAMES
        squeeze = 0.5 - 0.5 * math.cos(2 * math.pi * (done + phase))  # 0: the bell is open, 1: it is closed
        width, height = size * (1 - 0.38 * squeeze), size * (0.8 + 0.35 * squeeze)
        cx, cy = x + drift * (done - 0.5), y - climb * (done - 0.5)
        image = water.copy()
        draw = ImageDraw.Draw(image)
        for k in range(TENTACLES):
            side = (k / (TENTACLES - 1) - 0.5) * 1.5
            line = []
            for step in range(7):
                sway = math.sin(2 * math.pi * (done + phase) - step * 0.8) * step * 0.2
                line.append(((cx + side * width + sway) * SCALE, (cy + step * size * 0.2) * SCALE))
            draw.line(line, fill=tuple(round(c * 0.65) for c in colour), width=SCALE)
        box = [(cx - width) * SCALE, (cy - height) * SCALE, (cx + width) * SCALE, (cy + height) * SCALE]
        draw.pieslice(box, 180, 360, fill=colour)
        shine = [cx * SCALE - width * 2.2, (cy - height * 0.75) * SCALE, cx * SCALE, (cy - height * 0.35) * SCALE]
        draw.ellipse(shine, fill=tuple(round(c + (255 - c) * 0.6) for c in colour))
        frames.append(image.resize((SIDE, SIDE), Image.Resampling.LANCZOS))
    return name, frames


def jellyfish_zip(seed: int = 71) -> tuple[str, bytes]:
    """Clips ``<colour>/<n>.mp4``: the generator does not read the colour, the dataset page sorts by it."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(JELLYFISH):
            name, frames = jellyfish_frames(rng)
            # a fixed date: the same bytes every time
            archive.writestr(zipfile.ZipInfo(f"{name}/{i:03d}.mp4"), encode_mp4(frames, 200_000))
    return "jellyfish_clips.zip", buffer.getvalue()
