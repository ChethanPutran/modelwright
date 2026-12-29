"""The sample projects, in the order the UI offers them: every kind of data, each with a pipeline that runs on it."""

from __future__ import annotations

from backend.core.features.samples import (
    data,
    data_language,
)
from backend.core.features.samples.catalog import Sample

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
]

__all__ = ["SAMPLES"]
