"""Generated pictures, clips and graphs for the samples: captioned shapes, moving balls (with and without captions) and
small networks. Deterministic, no network. Same contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections.abc import Callable

from PIL import Image, ImageDraw

CAPTIONED_IMAGES = 200
CLIPS_PER_MOTION = 30
CLIP_FRAMES = 16
CLIP_SIDE = 64
GRAPHS_PER_CLASS = 150
_PICTURE_SIDE = 128
_BALL = 14

COLOURS = {"red": (220, 50, 47), "green": (60, 170, 80), "blue": (50, 110, 220), "yellow": (240, 200, 60)}
MOTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def _archive(name: str, files: dict[str, bytes]) -> tuple[str, bytes]:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in files.items():
            # A fixed entry date keeps the archive the same for the same seed
            archive.writestr(zipfile.ZipInfo(path), content, zipfile.ZIP_DEFLATED)
    return name, buffer.getvalue()


def _manifest(rows: list[dict[str, str]]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


def captioned_shapes_zip(seed: int = 29) -> tuple[str, bytes]:
    """Pictures of two coloured shapes and a sentence that says what is where: ``images/`` and ``manifest.jsonl``."""
    rng = random.Random(seed)
    files, rows = {}, []
    half = _PICTURE_SIDE // 2
    for i in range(CAPTIONED_IMAGES):
        image = Image.new("RGB", (_PICTURE_SIDE, _PICTURE_SIDE), (245, 245, 240))
        draw = ImageDraw.Draw(image)
        words = []
        for side in range(2):
            colour, shape, size = rng.choice(list(COLOURS)), rng.choice(("circle", "square")), rng.randint(28, 48)
            x, y = side * half + rng.randint(4, half - size - 4), rng.randint(4, _PICTURE_SIDE - size - 4)
            box = (x, y, x + size, y + size)
            if shape == "circle":
                draw.ellipse(box, fill=COLOURS[colour])
            else:
                draw.rectangle(box, fill=COLOURS[colour])
            words.append(f"a {colour} {shape}")
        png = io.BytesIO()
        image.save(png, format="PNG")
        files[f"images/{i:03d}.png"] = png.getvalue()
        rows.append({"image": f"images/{i:03d}.png", "caption": f"{words[0].capitalize()} to the left of {words[1]}."})
    return _archive("captioned_shapes.zip", {"manifest.jsonl": _manifest(rows), **files})


def _clip(rng: random.Random, motion: str, colour: str) -> bytes:
    """An MP4 of a ball that crosses a dark picture in one direction."""
    import av

    dx, dy = MOTIONS[motion]
    travel = CLIP_SIDE - _BALL - 4
    across = rng.randint(2, travel)  # where it is on the axis it does not move along
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width = stream.height = CLIP_SIDE
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = 400_000
        stream.thread_count = 1  # the same bytes every time
        for n in range(CLIP_FRAMES):
            done = 2 + round(travel * n / (CLIP_FRAMES - 1))
            along = done if dx + dy > 0 else travel + 4 - done
            x, y = (along, across) if dx else (across, along)
            image = Image.new("RGB", (CLIP_SIDE, CLIP_SIDE), (20, 24, 40))
            ImageDraw.Draw(image).ellipse((x, y, x + _BALL, y + _BALL), fill=COLOURS[colour])
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())
    return buffer.getvalue()


def moving_balls_zip(seed: int = 31) -> tuple[str, bytes]:
    """Clips ``balls/<left|right|up|down>/<n>.mp4``; only the motion tells the classes apart, no single frame does."""
    rng = random.Random(seed)
    return _archive(
        "moving_balls.zip",
        {
            f"balls/{motion}/{i:03d}.mp4": _clip(rng, motion, rng.choice(list(COLOURS)))
            for motion in MOTIONS
            for i in range(CLIPS_PER_MOTION)
        },
    )


def captioned_clips_zip(seed: int = 37) -> tuple[str, bytes]:
    """Clips of a moving ball with a sentence about each: ``videos/`` and ``manifest.jsonl``."""
    rng = random.Random(seed)
    files, rows = {}, []
    for i in range(len(MOTIONS) * CLIPS_PER_MOTION):
        motion, colour = rng.choice(list(MOTIONS)), rng.choice(list(COLOURS))
        files[f"videos/{i:03d}.mp4"] = _clip(rng, motion, colour)
        rows.append({"video": f"videos/{i:03d}.mp4", "caption": f"A {colour} ball moves {motion}."})
    return _archive("captioned_clips.zip", {"manifest.jsonl": _manifest(rows), **files})


Edges = list[tuple[int, int]]


def _ring(rng: random.Random, n: int) -> Edges:
    return [(i, (i + 1) % n) for i in range(n)]


def _tree(rng: random.Random, n: int) -> Edges:
    return [(rng.randrange(i), i) for i in range(1, n)]


def _communities(rng: random.Random, n: int) -> Edges:
    """Two groups with many links inside and one between them."""
    half = n // 2
    groups = (range(half), range(half, n))
    inside = [(a, b) for group in groups for a in group for b in group if a < b and rng.random() < 0.6]  # noqa: PLR2004
    return [*inside, (0, half)]


NETWORKS: dict[str, Callable[[random.Random, int], Edges]] = {
    "communities": _communities,
    "ring": _ring,
    "tree": _tree,
}


def networks_zip(seed: int = 41) -> tuple[str, bytes]:
    """Graphs ``networks/<communities|ring|tree>/<n>.json`` of 8 to 24 nodes, each with one random extra link."""
    rng = random.Random(seed)
    files = {}
    for name, make in NETWORKS.items():
        for i in range(GRAPHS_PER_CLASS):
            n = rng.randint(8, 24)
            a, b = rng.sample(range(n), 2)
            edges = [*make(rng, n), (a, b)]
            files[f"networks/{name}/{i:03d}.json"] = json.dumps({"nodes": n, "edges": edges}).encode()
    return _archive("networks.zip", files)
