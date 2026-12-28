"""Generated pictures for the samples: captioned shapes. Deterministic, no network. Same contract as ``data``."""

from __future__ import annotations

import io
import json
import random
import zipfile

from PIL import Image, ImageDraw

CAPTIONED_IMAGES = 200
_PICTURE_SIDE = 128

COLOURS = {"red": (220, 50, 47), "green": (60, 170, 80), "blue": (50, 110, 220), "yellow": (240, 200, 60)}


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
