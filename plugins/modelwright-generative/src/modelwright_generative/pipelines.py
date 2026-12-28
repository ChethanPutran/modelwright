"""The plugin's pipeline templates, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef
from backend.core.pipeline.engine.templates_library import _step

PIPELINE_TEMPLATES = [
    TemplateDef(
        id="image_generation",
        name="Image generation",
        summary="A diffusion Transformer that learns to draw your images.",
        description=(
            "Train the small diffusion Transformer (DiT) from Model Studio to turn noise into images like yours. "
            "Flow matching is an option of the training step."
        ),
        modality="image",
        tags=["model studio", "diffusion", "dit", "generative"],
        chips=["Images", "DiT", "Diffusion"],
        source="Folder of images",
        steps=[
            _step("graph", "model_graph", "Diffusion Transformer graph", "model"),
            _step("train", "training", "Train to remove noise", "train", model_type="graph", graph_task="diffusion"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph with an image and a time input."),
            TemplateInputDef(step="train", field="dataset_path", help="An uploaded image folder."),
        ],
        provide="A folder of images in one or more sub-folders.",
        estimate="Hours on the CPU for good pictures; a GPU is advised",
    ),
    TemplateDef(
        id="unified_autoregressive",
        name="Unified autoregressive (text and pictures)",
        summary="One model that draws from a caption and writes the caption of a picture.",
        description=(
            "A tokenizer turns every picture into a row of tokens. One causal Transformer then learns sequences that hold "
            "a caption and those tokens, sometimes the caption first and sometimes the picture, so the same model draws "
            "from a text and describes what it sees. Held-out records score both directions."
        ),
        modality="multimodal",
        tags=["model studio", "autoregressive", "tokenizer", "multimodal", "any to any"],
        chips=["Captions", "Picture tokens", "One sequence"],
        source="Pictures with captions",
        steps=[
            _step(
                "tokenizer",
                "training",
                "Picture tokenizer",
                "train",
                modality="image",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Unified writer",
                "train",
                modality="image_text",
                model_type="graph",
                graph_task="multimodal_autoregressive",
                latent_space=True,
                program_options="parts=caption+image,order=random,temperature=0.5",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Picture tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="images/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Unified autoregressive template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same pictures with captions."),
        ],
        provide="images/ with small pictures and a manifest.jsonl of image and caption.",
        estimate="About 30 minutes on the CPU for 32 x 32 pictures; a GPU for larger ones",
    ),
    TemplateDef(
        id="unified_diffusion",
        name="Unified diffusion (MMDiT)",
        summary="Draw from a caption with one Transformer over the words and the picture.",
        description=(
            "The letters of a caption and the patches of a noisy picture go through the same Transformer blocks as one "
            "sequence, so every patch attends to the words and the words to the picture. Flow matching teaches it to turn "
            "noise into the picture the caption describes."
        ),
        modality="multimodal",
        tags=["model studio", "flow matching", "multimodal", "text to image"],
        chips=["Captions", "Joint attention", "Pictures"],
        source="Pictures with captions",
        steps=[
            _step(
                "train",
                "training",
                "Train to draw",
                "train",
                modality="image_text",
                model_type="graph",
                graph_task="flow_matching",
                program_options="input_map=text:caption,target_field=image,steps=20",
            ),
        ],
        inputs=[
            TemplateInputDef(step="train", field="model_graph", help="The Unified diffusion template."),
            TemplateInputDef(step="train", field="dataset_path", help="images/ and manifest.jsonl."),
        ],
        provide="images/ with small pictures and a manifest.jsonl of image and caption.",
        estimate="About 30 minutes on the CPU for 32 x 32 pictures",
    ),
    TemplateDef(
        id="multimodal_masked",
        name="Multimodal masked generator (any to any)",
        summary="Fill in whatever is missing: the picture, the caption or parts of both.",
        description=(
            "A tokenizer turns pictures into tokens. A Transformer that sees a caption and those tokens at once learns to "
            "fill in hidden ones, many at a time; half of the time a whole part is hidden. It then makes a picture from a "
            "caption, a caption from a picture, or completes both."
        ),
        modality="multimodal",
        tags=["model studio", "masked", "tokenizer", "multimodal", "any to any"],
        chips=["Captions", "Picture tokens", "Filling in"],
        source="Pictures with captions",
        steps=[
            _step(
                "tokenizer",
                "training",
                "Picture tokenizer",
                "train",
                modality="image",
                model_type="graph",
                graph_task="tokenizer",
            ),
            _step(
                "generator",
                "training",
                "Filler",
                "train",
                modality="image_text",
                model_type="graph",
                graph_task="multimodal_masked",
                latent_space=True,
                program_options="parts=caption+image,steps=12",
            ),
        ],
        inputs=[
            TemplateInputDef(step="tokenizer", field="model_graph", help="The Picture tokenizer template."),
            TemplateInputDef(step="tokenizer", field="dataset_path", help="images/ and manifest.jsonl."),
            TemplateInputDef(step="generator", field="model_graph", help="The Multimodal masked generator template."),
            TemplateInputDef(step="generator", field="dataset_path", help="The same pictures with captions."),
        ],
        provide="images/ with small pictures and a manifest.jsonl of image and caption.",
        estimate="About 30 minutes on the CPU for 32 x 32 pictures",
    ),
]
