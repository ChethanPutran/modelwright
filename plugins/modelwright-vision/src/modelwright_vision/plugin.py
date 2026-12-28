"""The plugin's entry point (group ``modelwright.plugins``): the vision-language trainer, pictures with labelled boxes, the
templates and sample for captions and the guided project "Street eyes", under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.engines.ml.backends import Backend
from backend.core.features.plugins.context import PluginContext
from modelwright_vision import guided_street
from modelwright_vision.content import PIPELINE_TEMPLATES, SAMPLES
from modelwright_vision.image_annotation.modality import IMAGE_ANNOTATION
from modelwright_vision.templates import vision_templates

VLM = Backend(
    "hf-vlm",
    "Hugging Face vision-language models (LoRA)",
    modalities=("image_text", "multimodal"),
    tasks=("image_captioning",),
    trainer="modelwright_vision.trainer:train_vlm",
)


def register(context: PluginContext) -> None:
    context.register_training_backend(VLM)
    context.register_modality(IMAGE_ANNOTATION)
    context.register_content(
        pipeline_templates=PIPELINE_TEMPLATES,
        graph_templates=vision_templates(),
        samples=SAMPLES,
        guides=[guided_street.GUIDE],
    )
