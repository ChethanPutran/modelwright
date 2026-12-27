"""Caption images: a vision-language model (SmolVLM-256M by default) writes a caption for each image row. With the
Image-text output format the result is an image-text dataset (D24) for training a vision-language model; with a
generator upstream, it captions generated images (D25 §2).

The model loads once per run, through ``vlm_runtime`` (the code the VLM trainer, evaluation and model server use), on
the GPU when there is one. A preview captions only the first few images, so it stays within its time limit.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import Field, field_validator

from backend.core.engines.ml.runtime import vlm_runtime
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError, materialise
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
HUB_REPO = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
PREVIEW_IMAGES = 4  # images a preview captions; a build captions every one


class CaptionSettings(StepSettings):
    model: str = Field(
        default=DEFAULT_MODEL,
        description="A Hugging Face Hub model (org/name, downloaded once) or a model folder on the server",
        json_schema_extra={"label": "Model", "type": "text"},
    )
    prompt: str = Field(
        default=vlm_runtime.DEFAULT_PROMPT,
        min_length=1,
        max_length=500,
        json_schema_extra={"label": "Question", "type": "text"},
    )
    column: str = Field(
        default="caption",
        min_length=1,
        description="The column the caption goes in (Image-text output reads 'caption')",
        json_schema_extra={"label": "Caption column", "type": "text"},
    )
    keep_existing: bool = Field(
        default=True,
        description="Rows that already have a caption keep it",
        json_schema_extra={"label": "Keep existing captions", "type": "boolean"},
    )
    max_new_tokens: int = Field(
        default=32, ge=4, le=256, json_schema_extra={"label": "Longest caption (tokens)", "type": "number"}
    )
    batch_size: int = Field(
        default=8, ge=1, le=64, json_schema_extra={"label": "Batch size", "type": "number", "advanced": True}
    )

    @field_validator("model")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()


def _model_source(node_id: str, s: CaptionSettings, ctx: RunContext) -> str:
    """A Hub repository id as it is; anything else is a folder that must lie in the allowed input folders."""
    if HUB_REPO.match(s.model) and not s.model.startswith((".", "/")):
        return s.model
    try:
        return str(ctx.check_path(s.model))
    except StepError as exc:
        raise StepError(str(exc), node_id, "model") from exc


def run_caption(node_id: str, s: CaptionSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    todo = [
        i
        for i, row in enumerate(rows)
        if row.image is not None and not (s.keep_existing and str(row.fields.get(s.column) or "").strip())
    ]
    warnings: list[tuple[str, str | None]] = []
    if not any(row.image is not None for row in rows) and rows:
        raise StepError("Caption images needs image rows (an image folder or an image generator upstream)", node_id)
    if ctx.sample_rows is not None and len(todo) > PREVIEW_IMAGES:
        warnings.append(
            (f"The preview captions the first {PREVIEW_IMAGES} images; a build captions all {len(todo):,}", None)
        )
        todo = todo[:PREVIEW_IMAGES]
    out = list(rows)
    if not todo:
        return StepResult(out, warnings, outputs="nothing to caption")
    source = _model_source(node_id, s, ctx)
    ctx.progress(node_id, 0.0, f"Loading {s.model}")
    try:
        model, processor = vlm_runtime.load(source)
    except (OSError, ValueError) as exc:
        raise StepError(f"Cannot load the captioning model {s.model}: {exc}", node_id, "model") from exc
    device = str(next(model.parameters()).device)
    for start in range(0, len(todo), s.batch_size):
        ctx.checkpoint()
        batch = todo[start : start + s.batch_size]
        images = [materialise(image) for i in batch if (image := rows[i].image) is not None]
        captions = vlm_runtime.caption_images(
            model, processor, images, s.prompt, max_new_tokens=s.max_new_tokens, batch_size=s.batch_size
        )
        for i, caption in zip(batch, captions, strict=True):
            out[i] = rows[i].with_fields(**{s.column: caption})
        done = start + len(batch)
        ctx.progress(node_id, done / len(todo), f"Captioned {done:,} of {len(todo):,} images")
    empty = sum(1 for i in todo if not out[i].fields[s.column])
    if empty:
        warnings.append((f"{empty:,} captions came back empty", "max_new_tokens"))
    return StepResult(out, warnings, outputs=f"{len(todo):,} captioned on {device}", metrics={"device": device})


def _summary(s: Any) -> str:
    return f"{str(s.model).rsplit('/', 1)[-1]} → {s.column}"


STEPS = [
    StepDef(
        id="caption_images",
        name="Caption images",
        category="transform",
        icon="caption",
        description="A vision-language model writes a caption for each image (SmolVLM-256M by default).",
        settings=CaptionSettings,
        run=run_caption,
        summary=_summary,
        modalities=("image",),
        runs_model=True,
    ),
]
