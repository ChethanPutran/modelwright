"""Images from prompts: a text-to-image diffusion model (``diffusers``, the ``diffusion`` extra) draws each image from
one class's prompt, so the prompt's label is the image's label. Classes take turns, so they come out balanced.

The default model is SD-Turbo (one denoising step, no guidance). The model is a Hugging Face Hub repository,
downloaded into the Hub cache on first use; it runs on the GPU in half precision when torch finds one, else on the CPU
(slow). Files are written to the context's work folder as ``<label>/<index>.png``.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.core.engines.data_generation.kinds.base import GeneratorKind, KindSettings
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "stabilityai/sd-turbo"
HUB_REPO = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
LICENCE_WARNING = (
    "SD-Turbo and SDXL-Turbo are under the Stability AI Community Licence: free for research and for organisations "
    "with under US$1M annual revenue; check the licence of the model you choose before training a product on its images."
)
AVAILABLE = importlib.util.find_spec("diffusers") is not None


class ClassPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=1000)


class DiffusionSettings(KindSettings):
    model: str = Field(
        default=DEFAULT_MODEL,
        description="A text-to-image model on the Hugging Face Hub (org/name), downloaded on first use",
        json_schema_extra={"label": "Model", "type": "text"},
    )
    prompts: list[ClassPrompt] = Field(
        default_factory=lambda: [
            ClassPrompt(label="cat", prompt="a photo of a cat"),
            ClassPrompt(label="dog", prompt="a photo of a dog"),
        ],
        min_length=1,
        max_length=100,
        description="One row per class: its label and the prompt its images are drawn from",
        json_schema_extra={
            "label": "Classes",
            "type": "rows",
            "item_fields": [
                {"key": "label", "label": "Label", "type": "text"},
                {"key": "prompt", "label": "Prompt", "type": "text"},
            ],
        },
    )
    negative_prompt: str = Field(
        default="",
        max_length=1000,
        description="What the images should not show (ignored without guidance)",
        json_schema_extra={"label": "Negative prompt", "type": "text", "advanced": True},
    )
    steps: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Denoising steps: 1 to 4 for Turbo models, 20 to 50 for others",
        json_schema_extra={"label": "Steps", "type": "number"},
    )
    guidance_scale: float = Field(
        default=0.0,
        ge=0.0,
        le=20.0,
        description="How closely images follow the prompt: 0 for Turbo models, about 7 for others",
        json_schema_extra={"label": "Guidance", "type": "number", "step": 0.5},
    )
    image_size: int = Field(
        default=512,
        ge=64,
        le=1024,
        description="Width and height, a multiple of 8 (SD-Turbo: 512, SDXL-Turbo: 512 or 1024)",
        json_schema_extra={"label": "Image size (px)", "type": "number", "step": 8},
    )
    batch_size: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Images drawn at once (more is faster and needs more GPU memory)",
        json_schema_extra={"label": "Batch size", "type": "number", "advanced": True},
    )
    label_column: str = Field(
        default="label", min_length=1, json_schema_extra={"label": "Label column", "type": "text", "advanced": True}
    )

    @field_validator("model")
    @classmethod
    def _hub_repo(cls, value: str) -> str:
        value = value.strip()
        if not HUB_REPO.match(value):
            raise ValueError("enter a Hugging Face Hub model as org/name")
        return value

    @field_validator("image_size")
    @classmethod
    def _multiple_of_8(cls, value: int) -> int:
        if value % 8:
            raise ValueError("the image size must be a multiple of 8")
        return value


def load_pipeline(model: str) -> Any:
    """The text-to-image pipeline of ``model`` (a Hub repository or a local folder) on the GPU in half precision when
    there is one, else on the CPU. Blocking: downloads the model on first use."""
    import torch
    from diffusers import AutoPipelineForText2Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    logger.info("Loading the diffusion model %s on %s", model, device)
    pipeline = AutoPipelineForText2Image.from_pretrained(model, dtype=dtype)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to(device)


def generate_diffusion(s: DiffusionSettings, rows: int, ctx: GenerationContext) -> Iterator[GeneratedRecord]:
    import torch

    folder = ctx.folder()
    ctx.progress(0.0, f"Loading {s.model}")
    try:
        pipeline = ctx.model_loader(s) if ctx.model_loader is not None else load_pipeline(s.model)
    except (OSError, ValueError) as exc:
        raise GeneratorError(f"Cannot load the model {s.model}: {exc}", "settings.model") from exc
    device = getattr(pipeline, "device", "cpu")
    ctx.metrics["device"] = str(device)
    done = 0
    while done < rows:
        ctx.checkpoint()
        count = min(s.batch_size, rows - done)
        classes = [s.prompts[(done + i) % len(s.prompts)] for i in range(count)]
        generator = torch.Generator(device="cpu").manual_seed(ctx.seed + done)  # the same seed, the same images
        images = pipeline(
            prompt=[c.prompt for c in classes],
            negative_prompt=[s.negative_prompt] * count if s.negative_prompt and s.guidance_scale > 1 else None,
            num_inference_steps=s.steps,
            guidance_scale=s.guidance_scale,
            height=s.image_size,
            width=s.image_size,
            generator=generator,
        ).images
        for i, (cls, image) in enumerate(zip(classes, images, strict=True)):
            target = folder / cls.label / f"{done + i:07d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            image.save(target, format="PNG")
            yield GeneratedRecord({s.label_column: cls.label}, image=target)
        done += count
        ctx.progress(done / rows, f"Drew {done:,} of {rows:,} images")


KINDS = [
    GeneratorKind(
        id="image.diffusion",
        name="Images from prompts (diffusion)",
        modality="image",
        description="A diffusion model (SD-Turbo by default) draws images from your prompts, one class per prompt.",
        settings=DiffusionSettings,
        output="image_folder",
        label_field="label_column",
        generate=generate_diffusion if AVAILABLE else None,
        disabled_note=None if AVAILABLE else "Needs the diffusers package: uv sync with --extra diffusion",
        warning=LICENCE_WARNING,
        calls_model=True,
    ),
]
