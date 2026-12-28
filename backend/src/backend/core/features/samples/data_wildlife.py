"""Simulated night clips of a wildlife camera with a question about each, for the guided project "Forest camera".

An animal, or two of a kind, walks through the picture or stops halfway. Each clip has one question; the answer to some
questions needs the movement, not a single frame. Deterministic, same contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile
from dataclasses import dataclass

from PIL import Image, ImageDraw

CLIPS = 1600
SIDE, FRAMES = 48, 8
GROUND = 38
ANIMALS = {"fox": (232, 120, 40), "deer": (150, 100, 60), "rabbit": (225, 225, 225)}
QUESTIONS = ("Which animal is it?", "How many are there?", "Which way does it go?", "Does it stop?")
_NIGHT, _GRASS, _TREE = (18, 28, 48), (24, 58, 42), (34, 44, 50)


@dataclass(frozen=True)
class Scene:
    animal: str
    count: int
    way: str  # left | right
    stops: bool

    def answer(self, question: str) -> str:
        return {
            QUESTIONS[0]: f"A {self.animal}.",
            QUESTIONS[1]: "One." if self.count == 1 else "Two.",
            QUESTIONS[2]: f"To the {self.way}.",
            QUESTIONS[3]: "Yes, it stops." if self.stops else "No, it goes on.",
        }[question]


def _animal(draw: ImageDraw.ImageDraw, kind: str, x: float, way: int, step: int) -> None:
    """One animal with its nose towards ``way`` (1: right), its legs moving with ``step``."""
    colour = ANIMALS[kind]
    long, high, legs = {"fox": (11, 5, 3), "deer": (12, 6, 8), "rabbit": (6, 5, 2)}[kind]
    top = GROUND - legs - high
    draw.ellipse((x - long / 2, top, x + long / 2, top + high), fill=colour)
    nose = x + way * long / 2
    lift = 5 if kind == "deer" else 2
    draw.ellipse((nose - 2.5, top - lift, nose + 2.5, top - lift + 5), fill=colour)
    if kind == "deer":
        draw.line((nose, top - lift, nose - 3, top - lift - 6, nose + 3, top - lift - 5), fill=(200, 170, 130))
    elif kind == "rabbit":
        draw.line((nose - way, top - lift, nose - 2 * way, top - lift - 6), fill=colour, width=2)
    else:  # a bushy tail with a white tip
        tail = x - way * long / 2
        draw.line((tail, top + 2, tail - way * 6, top - 1), fill=colour, width=3)
        draw.point((tail - way * 7, top - 1), fill=(255, 255, 255))
    for i, leg in enumerate((-long / 3, long / 3)):
        swing = 1 if (step + i) % 2 else -1
        draw.line((x + leg, GROUND - legs - 1, x + leg + swing, GROUND), fill=colour)


def scene_frames(rng: random.Random, scene: Scene) -> list[Image.Image]:
    way = 1 if scene.way == "right" else -1
    start = SIDE / 2 - way * rng.uniform(13, 18)
    travel = rng.uniform(24, 30)
    halt = rng.randint(2, 3) if scene.stops else FRAMES
    trees = [rng.randrange(SIDE) for _ in range(3)]
    frames = []
    for n in range(FRAMES):
        image = Image.new("RGB", (SIDE, SIDE), _NIGHT)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, GROUND - 2, SIDE, SIDE), fill=_GRASS)
        for tree in trees:
            draw.rectangle((tree - 1, 0, tree + 1, GROUND - 2), fill=_TREE)
        walked = min(n, halt)
        x = start + way * travel * walked / (FRAMES - 1)
        for i in range(scene.count):
            _animal(draw, scene.animal, x - way * i * 15, way, walked)
        frames.append(image)
    return frames


def _mp4(frames: list[Image.Image]) -> bytes:
    import av

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width = stream.height = SIDE
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = 400_000
        stream.thread_count = 1  # the same bytes every time
        for image in frames:
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())
    return buffer.getvalue()


def wildlife_zip(seed: int = 59) -> tuple[str, bytes]:
    """``videos/`` and a ``manifest.jsonl`` with a video, a question and its answer (``caption``) in each line."""
    rng = random.Random(seed)
    rows, clips = [], {}
    for i in range(CLIPS):
        scene = Scene(
            rng.choice(list(ANIMALS)), rng.choice((1, 2)), rng.choice(("left", "right")), rng.choice((True, False))
        )
        question = QUESTIONS[i % len(QUESTIONS)]
        name = f"videos/{i:04d}.mp4"
        clips[name] = _mp4(scene_frames(rng, scene))
        rows.append(json.dumps({"video": name, "question": question, "caption": scene.answer(question)}))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in {"manifest.jsonl": ("\n".join(rows) + "\n").encode(), **clips}.items():
            archive.writestr(zipfile.ZipInfo(path), content)  # a fixed date: the same bytes every time
    return "wildlife_clips.zip", buffer.getvalue()
