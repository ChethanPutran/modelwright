"""The plugin's pipeline template and sample, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.samples.catalog import Sample
from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef
from backend.core.pipeline.engine.templates_library import _step
from modelwright_vision import data_shapes

PIPELINE_TEMPLATES = [
    TemplateDef(
        id="image_captioning",
        name="Image captioning",
        summary="Fine-tune a vision-language model on captions.",
        description=(
            "Check image and caption pairs, fine-tune SmolVLM with LoRA to write captions in their style, and score "
            "it with BLEU and CIDEr."
        ),
        modality="image",
        tags=["vlm", "pretrained", "lora", "captions"],
        chips=["Captions", "Fine-tune", "Eval"],
        source="Images with captions",
        steps=[
            _step("prepare", "featurize", "Check the pairs", "prep", modality="image_text"),
            _step(
                "train",
                "training",
                "SmolVLM fine-tune",
                "train",
                modality="image_text",
                model_type="vlm",
                model_name="HuggingFaceTB/SmolVLM-256M-Instruct",
            ),
            _step("evaluate", "evaluation", "Evaluate (BLEU, CIDEr)", "eval"),
        ],
        inputs=[TemplateInputDef(step="prepare", field="dataset_path", help="images/ and manifest.jsonl.")],
        provide="A dataset with images/ and a manifest.jsonl of image and caption.",
        estimate="Downloads SmolVLM first; a GPU is advised",
    ),
]

SAMPLES = [
    Sample(
        id="captioned_shapes",
        title="Captioned shapes",
        modality="image_text",
        modality_label="Images and text",
        description="Fine-tune a small vision-language model to say what a picture shows.",
        data_summary=f"{data_shapes.CAPTIONED_IMAGES} generated pictures with captions",
        estimate="downloads SmolVLM-256M first; a GPU is advised",
        pipeline_template_id="image_captioning",
        generate=data_shapes.captioned_shapes_zip,
        settings={"featurize": {"dataset_path": "{dataset}"}, "training": {"max_steps": 100, "batch_size": "2"}},
    ),
]
