"""The samples of the plugin's pipeline templates: small language models taught by preference and by reward."""

from __future__ import annotations

from typing import Any

from backend.core.features.samples.catalog import Sample
from modelwright_llm import data_samples as data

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
_ANSWERS = f"{data.ANSWER_PAIRS:,} generated questions, two answers each"
_ANSWER_STEPS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("table_file", "Answer pairs", {"dataset_id": "{dataset_id}"}),
    ("filter_preferences", "Keep pairs that teach something", {}),
    ("dedupe_rows", "Drop repeated rows", {}),
    ("write_dataset", "Write answer-pairs-clean", {"dataset": "answer-pairs-clean", "format": "jsonl"}),
)

SAMPLES: list[Sample] = [
    Sample(
        id="friendly_answers",
        title="Friendly answers",
        modality="text",
        modality_label="Text",
        description="Teach a small language model to prefer friendly answers to rude ones with DPO.",
        data_summary=_ANSWERS,
        estimate="about a minute on CPU",
        pipeline_template_id="preference_tuning",
        generate=data.answer_pairs_jsonl,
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
        generate=data.answer_pairs_jsonl,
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
        data_summary=f"{data.SUMS:,} generated sums",
        estimate="about 3 minutes on CPU",
        pipeline_template_id="reasoning_grpo",
        generate=data.sums_jsonl,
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
]
