"""Generated pictures of coloured shapes with captions: deterministic, no network."""

from __future__ import annotations

import io
import random

from PIL import Image, ImageDraw

from backend.core.features.samples.data_media import COLOURS, _archive, _manifest

CAPTIONED_IMAGES = 200
_PICTURE_SIDE = 128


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
