"""Small generated datasets for the sample projects: deterministic (fixed seeds), labelled as generated, no network.

Each generator returns ``(file name, bytes)`` that the dataset store takes like an upload, so the store's own checks
and metadata apply.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import wave
import zipfile
from array import array
from datetime import datetime, timedelta
from typing import Any

from PIL import Image, ImageDraw

SHAPES = ("circle", "square")
SHAPE_IMAGES_PER_CLASS = 60
PAINTER_IMAGES_PER_CLASS = 500  # enough batches in 100 epochs, the most a run may have, to learn to draw
IMAGE_SIDE = 32
HOUSE_ROWS = 600
STORY_LINES = 1500
SERIES_ROWS = 2000
TONES = {"low": 440.0, "high": 1760.0}  # class folder -> pitch in Hz
CLIPS_PER_CLASS = 60
CLIP_RATE = 8000


def shapes_zip(seed: int = 7, per_class: int = SHAPE_IMAGES_PER_CLASS) -> tuple[str, bytes]:
    """An image folder ``shapes/<circle|square>/<n>.png``: one bright shape on a dark background per image."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for shape in SHAPES:
            for i in range(per_class):
                image = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), tuple(rng.randint(0, 60) for _ in range(3)))
                draw = ImageDraw.Draw(image)
                size = rng.randint(10, 22)
                x, y = rng.randint(1, IMAGE_SIDE - size - 1), rng.randint(1, IMAGE_SIDE - size - 1)
                colour = tuple(rng.randint(150, 255) for _ in range(3))
                box = (x, y, x + size, y + size)
                if shape == "circle":
                    draw.ellipse(box, fill=colour)
                else:
                    draw.rectangle(box, fill=colour)
                png = io.BytesIO()
                image.save(png, format="PNG")
                archive.writestr(zipfile.ZipInfo(f"shapes/{shape}/{i:03d}.png"), png.getvalue(), zipfile.ZIP_DEFLATED)
    return "shapes.zip", buffer.getvalue()


STAR_CLASSES = ("planet", "no_planet")
STARS_PER_CLASS = 300
STAR_SIDE = 64
_STAR_READINGS = 64
_STAR_DRAW_SIDE = 128  # drawn larger and scaled down, so the dots are smooth


def _brightness(rng: random.Random, planet: bool) -> list[float]:
    """Readings of one star around 0: noise and a slow wobble, and with a planet one short dip while it passes."""
    wobble, periods, phase = rng.uniform(0, 0.10), rng.uniform(0.8, 2.5), rng.uniform(0, 2 * math.pi)
    noise = rng.uniform(0.02, 0.06)
    readings = [
        wobble * math.sin(periods * 2 * math.pi * i / _STAR_READINGS + phase) + rng.gauss(0, noise)
        for i in range(_STAR_READINGS)
    ]
    if planet:
        depth, width, centre = rng.uniform(0.08, 0.4), rng.randint(5, 12), rng.randint(12, _STAR_READINGS - 13)
        for i in range(_STAR_READINGS):
            inside = (width / 2 + 1.5 - abs(i - centre)) / 2  # 1 in the dip, sloping to 0 at its edges
            readings[i] -= depth * min(1.0, max(0.0, inside))
    return readings


def starlight_zip(seed: int = 5) -> tuple[str, bytes]:
    """An image folder ``starlight/<planet|no_planet>/<n>.png``: the simulated brightness of one star over time per
    image, as yellow dots on a night sky."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in STAR_CLASSES:
            for n in range(STARS_PER_CLASS):
                image = Image.new("RGB", (_STAR_DRAW_SIDE, _STAR_DRAW_SIDE), (8, 10, 28))
                draw = ImageDraw.Draw(image)
                for i, reading in enumerate(_brightness(rng, name == "planet")):
                    x, y = (i + 0.5) * _STAR_DRAW_SIDE / _STAR_READINGS, _STAR_DRAW_SIDE * (0.35 - reading)
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 214, 120))
                png = io.BytesIO()
                image.resize((STAR_SIDE, STAR_SIDE), Image.Resampling.LANCZOS).save(png, format="PNG")
                archive.writestr(zipfile.ZipInfo(f"starlight/{name}/{n:03d}.png"), png.getvalue(), zipfile.ZIP_DEFLATED)
    return "starlight.zip", buffer.getvalue()


HOUSE_FEATURES = ("area_m2", "rooms", "bathrooms", "age_years", "garage", "distance_km", "floor", "garden_m2")


def painter_shapes_zip() -> tuple[str, bytes]:
    """The same pictures as ``shapes_zip``, more of them."""
    return shapes_zip(per_class=PAINTER_IMAGES_PER_CLASS)


def house_prices_csv(seed: int = 11) -> tuple[str, bytes]:
    """A table of generated houses: eight numeric features and a ``price`` (in thousands) with noise."""
    rng = random.Random(seed)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([*HOUSE_FEATURES, "price"])
    for _ in range(HOUSE_ROWS):
        area = rng.uniform(35, 220)
        rooms = max(1, round(area / 30 + rng.uniform(-1, 1)))
        baths = max(1, round(rooms / 2.5 + rng.uniform(-0.5, 0.5)))
        age = rng.uniform(0, 80)
        garage = rng.choice((0, 1))
        distance = rng.uniform(0.5, 30)
        floor = rng.randint(0, 12)
        garden = rng.choice((0.0, rng.uniform(10, 400)))
        price = 40 + 2.1 * area + 9 * baths + 18 * garage - 0.6 * age - 3.2 * distance + 0.05 * garden
        price += rng.gauss(0, 12)
        row = [area, rooms, baths, age, garage, distance, floor, garden, max(price, 20.0)]
        writer.writerow([round(v, 2) if isinstance(v, float) else v for v in row])
    return "house_prices.csv", out.getvalue().encode()


_NAMES = ("Mila", "Oskar", "Ravi", "Lena", "Tomas", "Ada", "Kofi", "Ines")
_ANIMALS = ("fox", "owl", "rabbit", "turtle", "crow", "cat")
_PLACES = ("the forest", "the river", "the old mill", "the hill", "the market", "the garden")
_FEELINGS = ("happy", "curious", "tired", "brave", "quiet", "surprised")
_TEMPLATES = (
    "{name} walked to {place} and met a {feeling} {animal}.",
    "The {animal} asked {name} the way to {place}.",
    "One morning {name} found a {animal} near {place}, and it looked {feeling}.",
    "At {place}, the {feeling} {animal} told {name} a long story.",
    "{name} and the {animal} sat by {place} until the sun went down.",
)


def stories_jsonl(seed: int = 3) -> tuple[str, bytes]:
    """Short generated stories, one ``{"text": ...}`` per line, from a small grammar (for a tiny language model)."""
    rng = random.Random(seed)
    lines = []
    for _ in range(STORY_LINES):
        sentences = [
            rng.choice(_TEMPLATES).format(
                name=rng.choice(_NAMES),
                animal=rng.choice(_ANIMALS),
                place=rng.choice(_PLACES),
                feeling=rng.choice(_FEELINGS),
            )
            for _ in range(rng.randint(2, 5))
        ]
        lines.append(json.dumps({"text": " ".join(sentences)}))
    return "stories.jsonl", ("\n".join(lines) + "\n").encode()


def hourly_load_csv(seed: int = 5) -> tuple[str, bytes]:
    """A generated hourly series ``timestamp, load``: a daily and a weekly cycle, a slow trend and noise."""
    rng = random.Random(seed)
    start = datetime(2024, 1, 1)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["timestamp", "load"])
    for hour in range(SERIES_ROWS):
        daily = 20 * math.sin(2 * math.pi * hour / 24)
        weekly = 8 * math.sin(2 * math.pi * hour / (24 * 7))
        value = 100 + 0.005 * hour + daily + weekly + rng.gauss(0, 2)
        writer.writerow([(start + timedelta(hours=hour)).isoformat(), round(value, 3)])
    return "hourly_load.csv", out.getvalue().encode()


def tones_zip(seed: int = 13) -> tuple[str, bytes]:
    """An audio folder ``tones/<low|high>/<n>.wav``: one-second mono clips of a tone near its class's pitch."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for label, pitch in TONES.items():
            for i in range(CLIPS_PER_CLASS):
                step = 2 * math.pi * pitch * rng.uniform(0.9, 1.1) / CLIP_RATE
                volume = rng.uniform(6000, 20000)
                samples = array("h", (int(volume * math.sin(step * n) + rng.gauss(0, 300)) for n in range(CLIP_RATE)))
                wav = io.BytesIO()
                with wave.open(wav, "wb") as clip:
                    clip.setnchannels(1)
                    clip.setsampwidth(2)
                    clip.setframerate(CLIP_RATE)
                    clip.writeframes(samples.tobytes())
                # A fixed entry date keeps the archive the same for the same seed
                archive.writestr(zipfile.ZipInfo(f"tones/{label}/{i:03d}.wav"), wav.getvalue(), zipfile.ZIP_DEFLATED)
    return "tones.zip", buffer.getvalue()


WELL_READINGS = ("depth_m", "age_years", "iron_mg_l", "ph", "conductivity_us_cm", "temperature_c")
WELL_CLASSES = ("safe", "unsafe")
WELL_ROWS = 1500
WELL_DEEP_M = 150  # below the layers that hold arsenic
_WELL_DUPLICATES = 60
_WELL_GAPS = 90
_WELL_VILLAGES = ("Alipur", "Char Bhadra", "Dighi", "Kumarkhali", "Madhupur", "Shibganj")


def _well(rng: random.Random, flooded: bool = False) -> tuple[list[float], str]:
    """The readings of one well and whether its water is safe: arsenic collects at middle depths, with much iron and
    a high pH, and is rare in deep wells. After a flood the readings themselves shift."""
    depth = min(320.0, max(8.0, rng.lognormvariate(3.75, 0.75)))
    shallow = max(0.0, 1 - depth / 130)
    iron = max(0.05, rng.gauss(1.2 + 6 * shallow, 1.6))
    ph = rng.gauss(7.0 + 0.25 * shallow, 0.25)
    conductivity = max(120.0, rng.gauss(620 + 1.1 * depth, 170))
    if flooded:
        iron, ph, conductivity = iron * 1.9, ph - 0.5, conductivity * 0.45
    risk = 4.2 * math.sin(min(depth, 110) / 110 * math.pi) + 0.42 * iron + 2.2 * (ph - 7) - 5.4
    if depth > WELL_DEEP_M:
        risk -= 2.5
    unsafe = rng.random() < 1 / (1 + math.exp(-2.2 * risk))
    readings = [
        round(depth, 1),
        round(rng.uniform(1, 40), 1),
        round(iron, 2),
        round(ph, 2),
        float(round(conductivity)),
        round(rng.gauss(26.2, 0.7), 1),
    ]
    return readings, WELL_CLASSES[unsafe]


def wells_csv(seed: int = 9) -> tuple[str, bytes]:
    """A generated survey of village wells as it comes in from the field: readings and the laboratory's answer
    (``water``), with some rows entered twice, some readings missing and the village as text."""
    rng = random.Random(seed)
    rows: list[list[Any]] = []
    for _ in range(WELL_ROWS):
        readings, water = _well(rng)
        rows.append([rng.choice(_WELL_VILLAGES), *readings, water])
    for row in rng.sample(rows, _WELL_GAPS):
        row[1 + rng.randrange(len(WELL_READINGS))] = ""
    for row in rng.sample(rows, _WELL_DUPLICATES):
        rows.insert(rng.randrange(len(rows)), list(row))
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["village", *WELL_READINGS, "water"])
    writer.writerows(rows)
    return "wells.csv", out.getvalue().encode()


def well_readings(count: int, flooded: bool, seed: int = 21) -> list[list[float]]:
    """Readings of ``count`` other wells, without an answer, in the order of ``WELL_READINGS``."""
    rng = random.Random(seed)
    return [_well(rng, flooded)[0] for _ in range(count)]
