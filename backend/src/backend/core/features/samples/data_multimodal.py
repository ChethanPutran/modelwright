"""Generated data for the multimodal samples: small pictures with the sentence that says what they show. Drawings,
deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile

from PIL import Image, ImageDraw

PICTURES = 1200
SIDE = 32
SCALE = 4  # drawn larger and shrunk, for smooth edges
COLOURS = {"red": (220, 60, 50), "green": (60, 170, 80), "blue": (60, 110, 225), "yellow": (240, 200, 50)}
SHAPES = ("circle", "square", "triangle")
PLACES = {"left": (0.28, 0.5), "right": (0.72, 0.5), "top": (0.5, 0.28), "bottom": (0.5, 0.72), "middle": (0.5, 0.5)}
SIZES = {"small": 0.22, "big": 0.36}  # of the side
BACKGROUND = (238, 236, 228)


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
