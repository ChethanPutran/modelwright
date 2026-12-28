"""The sample projects, in the order the UI offers them: every kind of data, each with a pipeline that runs on it."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples import (
    data,
    data_language,
    data_media,
    data_multimodal,
)
from backend.core.features.samples.catalog import Sample

# Training settings of the small diffusion Transformers (plugins use them for sounds).
_SMALL_CLIPS: dict[str, Any] = {"max_steps": 0, "batch_size": "16", "learning_rate": 1e-3, "ema_decay": 0.995}


def _token_steps(epochs: int) -> dict[str, dict[str, Any]]:
    """Settings of a tokenizer step and of the generator step after it."""
    return {
        "training": {"dataset_path": "{dataset}", "max_steps": 0, "batch_size": "16"},
        "tokenizer": {"model_graph": "{graph}", "num_epochs": 40, "learning_rate": 2e-3},
        "generator": {"model_graph": "{generator_graph}", "num_epochs": epochs, "learning_rate": 1e-3},
    }


# Small enough to train on a CPU: a GPT for texts of one or two sentences. The settings of the language samples were
# chosen by running them: enough steps for clean sentences, and a leash (method_beta) that keeps them clean.
_SMALL_TEXTS: dict[str, dict[str, Any]] = {
    "tokenization": {"corpus_path": "{dataset}", "vocab_size": "2000"},
    "training": {
        "dataset_path": "{dataset}",
        "num_epochs": 40,
        "max_steps": 600,
        "learning_rate": 0.001,
        "early_stopping_patience": 0,
    },
}
_ANSWERS = f"{data_language.ANSWER_PAIRS:,} generated questions, two answers each"
_ANSWER_STEPS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("table_file", "Answer pairs", {"dataset_id": "{dataset_id}"}),
    ("filter_preferences", "Keep pairs that teach something", {}),
    ("dedupe_rows", "Drop repeated rows", {}),
    ("write_dataset", "Write answer-pairs-clean", {"dataset": "answer-pairs-clean", "format": "jsonl"}),
)

SAMPLES: list[Sample] = [
    Sample(
        id="shapes",
        title="Shapes",
        modality="vision",
        modality_label="Images",
        description="Tell circles from squares with a small CNN built in Model Studio.",
        data_summary=f"{2 * data.SHAPE_IMAGES_PER_CLASS} generated images",
        estimate="a few minutes on CPU",
        pipeline_template_id="image_classifier",
        generate=data.shapes_zip,
        settings={
            "model_graph": {"model_graph": "{graph}"},
            "training": {"model_graph": "{graph}", "dataset_path": "{dataset}", "num_epochs": 3},
            "evaluation": {"dataset_path": "{dataset}"},
        },
        skip=("optimization", "deployment"),
        graph_template="small_resnet_cnn",
        data_steps=(
            ("image_folder", "Shapes images", {"dataset_id": "{dataset_id}"}),
            ("remove_bad_files", "Drop unreadable files", {}),
            ("resize_normalise", "Resize 32 x 32", {"size": 32}),
            ("split", "Split 70/15/15", {"train": 0.7, "validation": 0.15, "test": 0.15}),
            ("augment", "Augment (train)", {"copies": 1}),
            ("write_dataset", "Write shapes-clean", {"dataset": "shapes-clean"}),
        ),
    ),
    Sample(
        id="house_prices",
        title="House prices",
        modality="tabular",
        modality_label="Tabular",
        description="Predict a house's price from eight columns with an MLP regressor.",
        data_summary=f"{data.HOUSE_ROWS:,} generated rows",
        estimate="about a minute on CPU",
        pipeline_template_id="tabular_classifier",
        generate=data.house_prices_csv,
        settings={
            "model_graph": {"model_graph": "{graph}"},
            "training": {
                "model_graph": "{graph}",
                "dataset_path": "{dataset}",
                "graph_task": "regression",
                "target_column": "price",
            },
            "evaluation": {"dataset_path": "{dataset}"},
        },
        skip=("batch_inference",),
        graph_template="mlp_regressor",
        task_id="regression",
        data_steps=(
            ("table_file", "House prices", {"dataset_id": "{dataset_id}"}),
            ("drop_missing", "Drop rows with gaps", {}),
            ("dedupe_rows", "Drop repeated rows", {}),
            ("split", "Split 70/15/15", {"train": 0.7, "validation": 0.15, "test": 0.15}),
            ("write_dataset", "Write house-prices-clean", {"dataset": "house-prices-clean", "format": "csv"}),
        ),
    ),
    Sample(
        id="tiny_stories",
        title="Tiny stories",
        modality="text",
        modality_label="Text",
        description="Train a tokenizer and a small language model from scratch on short generated stories.",
        data_summary=f"{data.STORY_LINES:,} generated stories",
        estimate="several minutes on CPU",
        pipeline_template_id="language_model_from_scratch",
        generate=data.stories_jsonl,
        settings={
            "preprocessing": {"input_path": "{dataset}"},
            "tokenization": {"vocab_size": "2000"},
            "training": {"max_steps": 200},
        },
        skip=("data_collection", "optimization"),
        data_steps=(
            ("table_file", "Stories", {"dataset_id": "{dataset_id}"}),
            ("clean_text", "Clean the texts", {}),
            ("filter_text", "Drop very short texts", {"min_chars": 40}),
            ("remove_near_duplicates", "Drop near duplicates", {}),
            ("write_dataset", "Write stories-clean", {"dataset": "stories-clean", "format": "jsonl"}),
        ),
    ),
    Sample(
        id="friendly_answers",
        title="Friendly answers",
        modality="text",
        modality_label="Text",
        description="Teach a small language model to prefer friendly answers to rude ones with DPO.",
        data_summary=_ANSWERS,
        estimate="about a minute on CPU",
        pipeline_template_id="preference_tuning",
        generate=data_language.answer_pairs_jsonl,
        settings={
            **_SMALL_TEXTS,
            "finetuning": {
                "dataset": "{dataset}",
                "max_steps": 200,
                "batch_size": 8,
                "learning_rate": 1e-5,
                "method_beta": 0.3,
            },
        },
        data_steps=_ANSWER_STEPS,
    ),
    Sample(
        id="friendly_answers_rlhf",
        title="Friendly answers, by reward",
        modality="text",
        modality_label="Text",
        description="The same lesson the RLHF way: learn a reward from preferences, then improve against it with PPO.",
        data_summary=_ANSWERS,
        estimate="about 2 minutes on CPU",
        pipeline_template_id="rlhf",
        generate=data_language.answer_pairs_jsonl,
        settings={
            **_SMALL_TEXTS,
            "finetuning": {
                "dataset": "{dataset}",
                "max_steps": 150,
                "batch_size": 8,
                "learning_rate": 2e-4,
                "method_beta": 0.3,
                "num_generations": 4,
                "max_new_tokens": 32,
            },
        },
        data_steps=_ANSWER_STEPS,
    ),
    Sample(
        id="sums",
        title="Sums",
        modality="text",
        modality_label="Text",
        description="Examples with mistakes teach a model to add badly; rewarding right answers (GRPO) improves it.",
        data_summary=f"{data_language.SUMS:,} generated sums",
        estimate="about 3 minutes on CPU",
        pipeline_template_id="reasoning_grpo",
        generate=data_language.sums_jsonl,
        settings={
            **_SMALL_TEXTS,
            "training": {**_SMALL_TEXTS["training"], "num_epochs": 60, "max_steps": 1000},
            "finetuning": {
                "dataset": "{dataset}",
                "max_steps": 300,
                "num_epochs": 5,
                "batch_size": 8,
                "learning_rate": 3e-4,
                "method_beta": 0.02,
                "num_generations": 8,
                "max_new_tokens": 8,
                "update_epochs": 2,
            },
        },
        data_steps=(
            ("table_file", "Sums", {"dataset_id": "{dataset_id}"}),
            ("dedupe_rows", "Drop repeated rows", {}),
            ("text_template", "Write the right answer out", {"template": "{prompt}\nThe answer is {answer}."}),
            ("write_dataset", "Write sums-correct", {"dataset": "sums-correct", "format": "jsonl"}),
        ),
    ),
    Sample(
        id="date_formats",
        title="Date formats",
        modality="text",
        modality_label="Text pairs",
        description="Turn dates as people write them into one standard form with an encoder-decoder Transformer.",
        data_summary=f"{data_language.DATE_PAIRS:,} generated pairs",
        estimate="about 7 minutes on CPU",
        pipeline_template_id="text_to_text",
        generate=data_language.date_pairs_jsonl,
        settings={
            "model_graph": {"model_graph": "{graph}"},
            "training": {
                "model_graph": "{graph}",
                "dataset_path": "{dataset}",
                "num_epochs": 10,
                "max_steps": 0,
                "batch_size": "32",
                "learning_rate": 1e-3,
                "early_stopping_patience": 0,
            },
            "evaluation": {"dataset_path": "{dataset}"},
        },
        graph_template="transformer_seq2seq",
        task_id="seq2seq",
        data_steps=(
            ("table_file", "Date pairs", {"dataset_id": "{dataset_id}"}),
            ("drop_missing", "Drop rows with gaps", {}),
            ("dedupe_rows", "Drop repeated rows", {}),
            ("split", "Split 80/10/10", {"train": 0.8, "validation": 0.1, "test": 0.1}),
            ("write_dataset", "Write date-pairs-clean", {"dataset": "date-pairs-clean", "format": "jsonl"}),
        ),
    ),
    Sample(
        id="shape_painter",
        title="Shape painter",
        modality="vision",
        modality_label="Images",
        description="A small diffusion Transformer learns to draw simple, rough shapes from noise.",
        data_summary=f"{2 * data.PAINTER_IMAGES_PER_CLASS} generated images",
        estimate="about 7 minutes on CPU",
        pipeline_template_id="image_generation",
        generate=data.painter_shapes_zip,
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
        id="captioned_shapes",
        title="Captioned shapes",
        modality="image_text",
        modality_label="Images and text",
        description="Fine-tune a small vision-language model to say what a picture shows.",
        data_summary=f"{data_media.CAPTIONED_IMAGES} generated pictures with captions",
        estimate="downloads SmolVLM-256M first; a GPU is advised",
        pipeline_template_id="image_captioning",
        generate=data_media.captioned_shapes_zip,
        settings={"featurize": {"dataset_path": "{dataset}"}, "training": {"max_steps": 100, "batch_size": "2"}},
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
        settings=_token_steps(30),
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
        settings={"training": {"dataset_path": "{dataset}", "model_graph": "{graph}", "num_epochs": 60, **_SMALL_CLIPS}},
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
        settings=_token_steps(60),
        graph_template="picture_tokenizer",
        task_id="tokenizer",
        more_graphs={"{generator_graph}": "multimodal_filler"},
    ),
]

__all__ = ["SAMPLES"]
