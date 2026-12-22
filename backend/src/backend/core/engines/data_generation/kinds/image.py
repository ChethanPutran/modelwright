"""Procedural images: one coloured shape per image on a noisy background; the shape is the label, so labels are exact.
Files are written to the context's work folder as ``<label>/<index>.png``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext

Shape = Literal["circle", "square", "triangle", "cross"]
SHAPES: tuple[Shape, ...] = ("circle", "square", "triangle", "cross")
DEFAULT_SHAPES: tuple[Shape, ...] = ("circle", "square", "triangle")


class ShapesSettings(KindSettings):
    shapes: list[Shape] = Field(
        default_factory=lambda: list(DEFAULT_SHAPES),
        min_length=2,
        description="Classes: one shape per image",
        json_schema_extra={
            "label": "Shapes",
            "type": "multiselect",
            "options": [{"value": s, "label": s.title()} for s in SHAPES],
        },
    )
    image_size: int = Field(default=64, ge=16, le=512, json_schema_extra={"label": "Image size (px)", "type": "number"})
    min_scale: float = Field(
        default=0.3,
        ge=0.1,
        le=0.9,
        description="Smallest shape, as a share of the image",
        json_schema_extra={"label": "Smallest shape", "type": "number", "step": 0.05},
    )
    max_scale: float = Field(
        default=0.8, ge=0.1, le=0.95, json_schema_extra={"label": "Largest shape", "type": "number", "step": 0.05}
    )
    background_noise: float = Field(
        default=0.1, ge=0, le=1, json_schema_extra={"label": "Background noise", "type": "probability"}
    )
    label_column: str = Field(
        default="label", min_length=1, json_schema_extra={"label": "Label column", "type": "text", "advanced": True}
    )


def _draw(shape: Shape, size: int, s: ShapesSettings, rng: np.random.Generator) -> Image.Image:
    base = rng.integers(0, 256, 3)
    noise = rng.normal(0, 255 * s.background_noise, (size, size, 3)) if s.background_noise else 0
    pixels = np.clip(np.full((size, size, 3), base, dtype=float) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels, "RGB")
    draw = ImageDraw.Draw(img)
    side = rng.uniform(min(s.min_scale, s.max_scale), max(s.min_scale, s.max_scale)) * size
    cx, cy = rng.uniform(side / 2, size - side / 2, 2)
    box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    colour = tuple(int(c) for c in (255 - base + rng.integers(-40, 41, 3)).clip(0, 255))
    if shape == "circle":
        draw.ellipse(box, fill=colour)
    elif shape == "square":
        draw.rectangle(box, fill=colour)
    elif shape == "triangle":
        draw.polygon([(cx, box[1]), (box[0], box[3]), (box[2], box[3])], fill=colour)
    else:
        bar = side / 4
        draw.rectangle((box[0], cy - bar / 2, box[2], cy + bar / 2), fill=colour)
        draw.rectangle((cx - bar / 2, box[1], cx + bar / 2, box[3]), fill=colour)
    return img


def generate_shapes(s: ShapesSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    rng = np.random.default_rng(ctx.seed)
    folder = ctx.folder()
    for index in range(rows):
        ctx.checkpoint()
        shape = s.shapes[int(rng.integers(len(s.shapes)))]
        target = folder / shape / f"{index:07d}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        _draw(shape, s.image_size, s, rng).save(target, format="PNG")
        yield GeneratedRecord({s.label_column: shape}, image=target)


KINDS = [
    GeneratorKind(
        id="image.shapes",
        name="Procedural shapes",
        modality="image",
        description="One shape per image (circle, square, triangle, cross) on a noisy background; the shape is the label.",
        settings=ShapesSettings,
        output="image_folder",
        label_field="label_column",
        generate=generate_shapes,
    ),
    GeneratorKind(
        id="image.diffusion",
        name="Images from prompts (diffusion)",
        modality="image",
        description="A diffusion model draws images from your prompts, one class per prompt.",
        settings=KindSettings,
        output="image_folder",
        disabled_note="Coming soon (D25 phase 4)",
    ),
]
