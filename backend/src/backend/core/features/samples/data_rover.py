"""Simulated clips of a rover on tiles, seen from above, with the actions that moved it, for the video world model.

The rover first waits, then follows three actions. A rock or the edge stops it. Drawings, not real footage.
Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile

from PIL import Image, ImageDraw

from backend.core.features.samples.mp4 import encode_mp4

ROVERS = 800
SIDE, TILE = 32, 8
TILES = SIDE // TILE
SCALE = 4  # drawn larger and shrunk, for smooth edges
MOVES = 3
ACTIONS = {"stay": (0, 0), "up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
ROCKS = 2
SAND, SAND_DARK, ROCK, BODY, LIGHT = (196, 120, 78), (184, 108, 68), (92, 82, 86), (232, 236, 244), (70, 150, 250)

Place = tuple[int, int]


def _picture(rover: tuple[float, float], rocks: list[Place]) -> Image.Image:
    size = TILE * SCALE
    image = Image.new("RGB", (SIDE * SCALE, SIDE * SCALE), SAND)
    draw = ImageDraw.Draw(image)
    for column in range(TILES):
        for row in range(TILES):
            if (column + row) % 2:
                draw.rectangle(
                    (column * size, row * size, (column + 1) * size - 1, (row + 1) * size - 1), fill=SAND_DARK
                )
    for column, row in rocks:
        draw.ellipse((column * size + 2, row * size + 2, (column + 1) * size - 3, (row + 1) * size - 3), fill=ROCK)
    x, y = rover[0] * size, rover[1] * size
    draw.rounded_rectangle((x + 4, y + 4, x + size - 5, y + size - 5), radius=6, fill=BODY)
    draw.ellipse((x + 11, y + 11, x + size - 12, y + size - 12), fill=LIGHT)
    return image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)


def drive(start: Place, rocks: list[Place], actions: list[str]) -> list[Image.Image]:
    """Two frames of waiting, then two for every action: halfway and arrived."""
    here = start
    frames = [_picture(here, rocks)] * 2
    for action in actions:
        dx, dy = ACTIONS[action]
        there = (here[0] + dx, here[1] + dy)
        if there in rocks or not (0 <= there[0] < TILES and 0 <= there[1] < TILES):
            there = here
        halfway = ((here[0] + there[0]) / 2, (here[1] + there[1]) / 2)
        frames += [_picture(halfway, rocks), _picture(there, rocks)]
        here = there
    return frames


def rover_zip(seed: int = 97) -> tuple[str, bytes]:
    """``videos/<n>.mp4`` and a ``manifest.jsonl`` of video, caption (the actions in words) and action (their numbers)."""
    rng = random.Random(seed)
    names = list(ACTIONS)
    places = [(column, row) for column in range(TILES) for row in range(TILES)]
    buffer = io.BytesIO()
    rows = []
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(ROVERS):
            start, *rocks = rng.sample(places, ROCKS + 1)
            actions = [rng.choice(names) for _ in range(MOVES)]
            name = f"videos/{i:03d}.mp4"
            archive.writestr(zipfile.ZipInfo(name), encode_mp4(drive(start, rocks, actions), 300_000))
            caption = ", ".join(actions)
            rows.append(json.dumps({"video": name, "caption": caption, "action": [names.index(a) for a in actions]}))
        archive.writestr(zipfile.ZipInfo("manifest.jsonl"), "\n".join(rows))
    return "rover.zip", buffer.getvalue()
