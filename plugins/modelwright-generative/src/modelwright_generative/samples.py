"""The plugin's sample projects, under the ids they had in the core (D27 §7), and the training settings that the samples
of the audio and video plugins share with them."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import data
from backend.core.features.samples.catalog import Sample
from modelwright_generative import data_multimodal

PAINTER_IMAGES_PER_CLASS = 500  # enough batches in 100 epochs, the most a run may have, to learn to draw
# Training settings of the small diffusion Transformers.
SMALL_GENERATOR: dict[str, Any] = {"max_steps": 0, "batch_size": "16", "learning_rate": 1e-3, "ema_decay": 0.995}


def token_steps(epochs: int) -> dict[str, dict[str, Any]]:
    """Settings of a tokenizer step and of the generator step after it."""
    return {
        "training": {"dataset_path": "{dataset}", "max_steps": 0, "batch_size": "16"},
        "tokenizer": {"model_graph": "{graph}", "num_epochs": 40, "learning_rate": 2e-3},
        "generator": {"model_graph": "{generator_graph}", "num_epochs": epochs, "learning_rate": 1e-3},
    }


def painter_shapes_zip() -> tuple[str, bytes]:
    """More of the same shapes than the classifier needs: a generator learns from many small pictures."""
    return data.shapes_zip(per_class=PAINTER_IMAGES_PER_CLASS)


SAMPLES = [
    Sample(
        id="shape_painter",
        title="Shape painter",
        modality="vision",
        modality_label="Images",
        description="A small diffusion Transformer learns to draw simple, rough shapes from noise.",
        data_summary=f"{2 * PAINTER_IMAGES_PER_CLASS} generated images",
        estimate="about 7 minutes on CPU",
        pipeline_template_id="image_generation",
        generate=painter_shapes_zip,
        settings={
            "model_graph": {"model_graph": "{graph}"},
            # Flow matching with averaged weights draws whole shapes where DDPM leaves holes after the same steps.
            "training": {
                "model_graph": "{graph}",
                "dataset_path": "{dataset}",
                "graph_task": "flow_matching",
                "num_epochs": 100,
                "max_steps": 0,
                "batch_size": "16",
                "learning_rate": 1e-3,
                "ema_decay": 0.995,
            },
        },
        graph_template="tiny_dit",
        task_id="diffusion",
    ),
    Sample(
        id="shapes_both_ways",
        title="Shapes both ways",
        modality="multimodal",
        modality_label="Multimodal",
        description="One small Transformer draws a shape from its caption and writes the caption of a picture.",
        data_summary=f"{data_multimodal.PICTURES:,} generated pictures with captions",
        estimate="about 30 minutes on CPU",
        pipeline_template_id="unified_autoregressive",
        generate=data_multimodal.captioned_pictures_zip,
        settings=token_steps(30),
        graph_template="picture_tokenizer",
        task_id="tokenizer",
        more_graphs={"{generator_graph}": "unified_writer"},
    ),
    Sample(
        id="shapes_from_words",
        title="Shapes from words",
        modality="multimodal",
        modality_label="Multimodal",
        description="A Transformer that attends to the words and the picture together turns noise into the shape a caption names.",
        data_summary=f"{data_multimodal.PICTURES:,} generated pictures with captions",
        estimate="about 30 minutes on CPU",
        pipeline_template_id="unified_diffusion",
        generate=data_multimodal.captioned_pictures_zip,
        settings={
            "training": {"dataset_path": "{dataset}", "model_graph": "{graph}", "num_epochs": 60, **SMALL_GENERATOR}
        },
        graph_template="unified_flow",
        task_id="flow_matching",
    ),
    Sample(
        id="fill_in_shapes",
        title="Fill in shapes",
        modality="multimodal",
        modality_label="Multimodal",
        description="Hide the picture, the caption or parts of both: one model fills in whatever is missing.",
        data_summary=f"{data_multimodal.PICTURES:,} generated pictures with captions",
        estimate="about 45 minutes on CPU",
        pipeline_template_id="multimodal_masked",
        generate=data_multimodal.captioned_pictures_zip,
        settings=token_steps(60),
        graph_template="picture_tokenizer",
        task_id="tokenizer",
        more_graphs={"{generator_graph}": "multimodal_filler"},
    ),
]
