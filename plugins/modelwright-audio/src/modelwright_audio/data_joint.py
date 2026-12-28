"""Generated clips of a bouncing ball with the knock of every bounce and a description: deterministic drawings and
synthesised sounds."""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw

from backend.core.features.samples.data_multimodal import BACKGROUND, COLOURS, SCALE, SIDE, _archive
from backend.core.features.samples.mp4 import encode_mp4
from modelwright_audio.data_sounds import RATE, SECONDS, wav_bytes

CLIPS = 600
FRAMES, FRAME_RATE = 8, 8
BALLS = {"small": (0.16, 900.0), "big": (0.28, 260.0)}  # radius (of the side) and the pitch of its knock in Hz
BOUNCES = {1: "once", 2: "twice", 3: "three times"}
KNOCK_SECONDS, KNOCK_DECAY = 0.12, 40.0
FLOOR = (90, 78, 64)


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
