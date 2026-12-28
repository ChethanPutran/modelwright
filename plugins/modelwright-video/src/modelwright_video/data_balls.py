"""Generated clips of a moving ball, with and without captions: deterministic, no network."""

from __future__ import annotations

import io
import random

from PIL import Image, ImageDraw

from backend.core.features.samples.data_media import COLOURS, _archive, _manifest

CLIPS_PER_MOTION = 30
CLIP_FRAMES = 16
CLIP_SIDE = 64
_BALL = 14
MOTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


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
