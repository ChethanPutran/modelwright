"""Simulated pictures of a street crossing with a sentence that says what is there, for the guided project "Street eyes".

Every picture is drawn here: a traffic light, perhaps a vehicle that comes from the left or the right, and the weather.
Made to teach captioning, never to help anyone cross a real street. Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile

from PIL import Image, ImageDraw

STREET_PICTURES = 2400
SIDE = 64
LIGHTS = {"red": (230, 50, 45), "green": (50, 200, 90)}
COLOURS = {"red": (200, 45, 40), "blue": (45, 95, 210), "yellow": (240, 200, 50), "white": (240, 240, 240)}
VEHICLES = {"car": (18, 8), "bus": (30, 14), "bike": (12, 6)}
WEATHER = {"It is sunny.": (140, 200, 245), "It rains.": (120, 130, 145), "It is dark.": (22, 26, 52)}
_ROAD_TOP, _ROAD_BOTTOM = 34, 58


def _vehicle(draw: ImageDraw.ImageDraw, rng: random.Random, kind: str, colour: str, side: str) -> None:
    """A vehicle on the road, its lamp in front: it drives right when it comes from the left."""
    width, height = VEHICLES[kind]
    left = rng.randint(2, 14) if side == "left" else rng.randint(SIDE - 14 - width, SIDE - 2 - width)
    ground = rng.randint(_ROAD_TOP + 16, _ROAD_BOTTOM - 2)
    fill, wheel = COLOURS[colour], (15, 15, 18)
    if kind == "bike":
        draw.line((left + 2, ground - 5, left + 6, ground - 11, left + width - 2, ground - 5), fill=fill, width=2)
        draw.ellipse((left + 4, ground - 16, left + 8, ground - 12), fill=(235, 190, 150))
    else:
        draw.rectangle((left, ground - height, left + width, ground - 2), fill=fill)
        if kind == "car":
            draw.rectangle((left + 4, ground - height - 5, left + width - 4, ground - height), fill=fill)
        for x in range(left + 3, left + width - 4, 6):
            top = ground - height + (2 if kind == "bus" else -4)
            draw.rectangle((x, top, x + 3, top + 3), fill=(175, 215, 235))
    for x in (left + 1, left + width - 5):
        draw.ellipse((x, ground - 4, x + 4, ground), fill=wheel)
    front = left + width - 1 if side == "left" else left - 1
    draw.rectangle((front, ground - 6, front + 2, ground - 4), fill=(255, 245, 160))


def street_picture(rng: random.Random) -> tuple[Image.Image, str]:
    """One crossing and the sentence that describes it."""
    light, weather = rng.choice(list(LIGHTS)), rng.choice(list(WEATHER))
    image = Image.new("RGB", (SIDE, SIDE), WEATHER[weather])
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, _ROAD_TOP, SIDE, _ROAD_BOTTOM), fill=(70, 72, 78))
    draw.rectangle((0, _ROAD_BOTTOM, SIDE, SIDE), fill=(165, 160, 150))
    post = rng.randint(24, 36)
    draw.line((post + 4, 22, post + 4, _ROAD_TOP), fill=(40, 40, 44), width=2)
    draw.rectangle((post, 4, post + 8, 22), fill=(30, 30, 34))
    top = 6 if light == "red" else 14
    draw.ellipse((post + 1, top, post + 7, top + 6), fill=LIGHTS[light])
    words = [f"{light.capitalize()} light."]
    if rng.random() < 0.75:  # noqa: PLR2004 (one street in four is empty)
        kind, colour, side = rng.choice(list(VEHICLES)), rng.choice(list(COLOURS)), rng.choice(("left", "right"))
        _vehicle(draw, rng, kind, colour, side)
        words.append(f"A {colour} {kind} comes from the {side}.")
    else:
        words.append("The road is empty.")
    if weather == "It rains.":
        for _ in range(26):
            x, y = rng.randrange(SIDE), rng.randrange(SIDE)
            draw.line((x, y, x - 1, y + 4), fill=(190, 205, 225))
    return image, " ".join([*words, weather])


def street_zip(seed: int = 43) -> tuple[str, bytes]:
    """``images/`` and a ``manifest.jsonl`` with each picture's file and caption."""
    rng = random.Random(seed)
    files, rows = {}, []
    for i in range(STREET_PICTURES):
        image, caption = street_picture(rng)
        png = io.BytesIO()
        image.save(png, format="PNG")
        name = f"images/{i:04d}.png"
        files[name] = png.getvalue()
        rows.append(json.dumps({"image": name, "caption": caption}))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in {"manifest.jsonl": ("\n".join(rows) + "\n").encode(), **files}.items():
            archive.writestr(zipfile.ZipInfo(path), content, zipfile.ZIP_DEFLATED)  # a fixed date: the same bytes
    return "street_scenes.zip", buffer.getvalue()
