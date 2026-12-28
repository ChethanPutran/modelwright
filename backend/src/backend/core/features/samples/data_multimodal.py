"""Generated data for the multimodal samples: small pictures with the sentence that says what they show, and clips of a
bouncing ball with the knock of every bounce and a description. Drawings and synthesised sounds, deterministic, same
contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from backend.core.features.samples.data_sounds import RATE, SECONDS, wav_bytes
from backend.core.features.samples.mp4 import encode_mp4

PICTURES = 1200
CLIPS = 600
SIDE = 32
FRAMES, FRAME_RATE = 8, 8
SCALE = 4  # drawn larger and shrunk, for smooth edges
COLOURS = {"red": (220, 60, 50), "green": (60, 170, 80), "blue": (60, 110, 225), "yellow": (240, 200, 50)}
SHAPES = ("circle", "square", "triangle")
PLACES = {"left": (0.28, 0.5), "right": (0.72, 0.5), "top": (0.5, 0.28), "bottom": (0.5, 0.72), "middle": (0.5, 0.5)}
SIZES = {"small": 0.22, "big": 0.36}  # of the side
BACKGROUND = (238, 236, 228)
BALLS = {"small": (0.16, 900.0), "big": (0.28, 260.0)}  # radius (of the side) and the pitch of its knock in Hz
BOUNCES = {1: "once", 2: "twice", 3: "three times"}
KNOCK_SECONDS, KNOCK_DECAY = 0.12, 40.0
FLOOR = (90, 78, 64)


def _archive(name: str, files: list[tuple[str, bytes]], rows: list[dict[str, str]]) -> tuple[str, bytes]:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in files:
            archive.writestr(zipfile.ZipInfo(path), content, zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("manifest.jsonl"), "\n".join(json.dumps(r) for r in rows))
    return name, buffer.getvalue()


def picture(colour: str, shape: str, place: str, size: str, jitter: tuple[float, float]) -> Image.Image:
    """One shape on a plain background, drawn large and shrunk to ``SIDE`` pixels."""
    big = SIDE * SCALE
    image = Image.new("RGB", (big, big), BACKGROUND)
    draw = ImageDraw.Draw(image)
    cx, cy = ((PLACES[place][k] + jitter[k]) * big for k in (0, 1))
    r = SIZES[size] * big / 2
    if shape == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=COLOURS[colour])
    elif shape == "square":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=COLOURS[colour])
    else:
        draw.polygon([(cx, cy - r), (cx + r, cy + r * 0.8), (cx - r, cy + r * 0.8)], fill=COLOURS[colour])
    return image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)


def captioned_pictures_zip(seed: int = 83) -> tuple[str, bytes]:
    """``images/<n>.png`` and a ``manifest.jsonl`` of image and caption, such as "a big red circle on the left"."""
    rng = random.Random(seed)
    files, rows = [], []
    for i in range(PICTURES):
        colour, shape, place, size = (rng.choice(list(v)) for v in (COLOURS, SHAPES, PLACES, SIZES))
        jitter = (rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04))
        png = io.BytesIO()
        picture(colour, shape, place, size, jitter).save(png, format="PNG")
        name = f"images/{i:04d}.png"
        files.append((name, png.getvalue()))
        where = (
            "in the middle"
            if place == "middle"
            else f"at the {place}"
            if place in ("top", "bottom")
            else f"on the {place}"
        )
        rows.append({"image": name, "caption": f"a {size} {colour} {shape} {where}"})
    return _archive("captioned_pictures.zip", files, rows)


def _heights(bounces: int, phase: float) -> list[float]:
    """The ball's height above the floor (0 to 1) in every frame: ``bounces`` arcs over the clip."""
    times = np.arange(FRAMES) / FRAMES
    arc = (times * bounces + phase) % 1.0
    return [float(4 * a * (1 - a)) for a in arc]


def _knocks(bounces: int, phase: float, pitch: float, rng: random.Random) -> np.ndarray:
    """The sound of the clip: a short knock whenever the ball meets the floor, with a little room noise."""
    n = int(RATE * SECONDS)
    t = np.arange(n) / RATE
    sound = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.004, n)
    length = FRAMES / FRAME_RATE
    hits = [(k - phase) / bounces * length for k in range(bounces + 2)]
    for hit in hits:
        if 0 <= hit < length:
            after = t - hit
            on = (after >= 0) & (after < KNOCK_SECONDS)
            sound[on] += 0.6 * np.sin(2 * np.pi * pitch * after[on]) * np.exp(-KNOCK_DECAY * after[on])
    return sound


def _clip_frames(colour: str, radius: float, x: float, heights: list[float]) -> list[Image.Image]:
    big, frames = SIDE * SCALE, []
    floor = big * 0.84
    r = radius * big / 2
    for h in heights:
        image = Image.new("RGB", (big, big), BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, floor, big, big), fill=FLOOR)
        cy = floor - r - h * (floor - 2 * r - big * 0.06)
        draw.ellipse((x * big - r, cy - r, x * big + r, cy + r), fill=COLOURS[colour])
        frames.append(image.resize((SIDE, SIDE), Image.Resampling.LANCZOS))
    return frames


def bouncing_balls_zip(seed: int = 89) -> tuple[str, bytes]:
    """``videos/<n>.mp4``, ``audio/<n>.wav`` (a knock at every bounce, low for a big ball) and a ``manifest.jsonl`` of
    description, clip and sound, such as "a big blue ball bounces twice"."""
    rng = random.Random(seed)
    files, rows = [], []
    for i in range(CLIPS):
        colour, size, bounces = rng.choice(list(COLOURS)), rng.choice(list(BALLS)), rng.choice(list(BOUNCES))
        phase = rng.uniform(0.05, 0.35)
        radius, pitch = BALLS[size]
        frames = _clip_frames(colour, radius, rng.uniform(0.3, 0.7), _heights(bounces, phase))
        names = f"videos/{i:03d}.mp4", f"audio/{i:03d}.wav"
        files += [
            (names[0], encode_mp4(frames, 200_000, FRAME_RATE)),
            (names[1], wav_bytes(_knocks(bounces, phase, pitch, rng))),
        ]
        rows.append(
            {"description": f"a {size} {colour} ball bounces {BOUNCES[bounces]}", "clip": names[0], "sound": names[1]}
        )
    return _archive("bouncing_balls.zip", files, rows)
