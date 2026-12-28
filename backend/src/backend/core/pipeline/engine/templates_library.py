"""Pipeline templates for language models taught by preference and reward, generated images, text pairs, captions,
video and graph data. The samples (``core/features/samples``) fill them with generated data."""

from __future__ import annotations

from typing import Any

from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef, TemplateStepDef

# A GPT small enough to train from scratch on a CPU; longer than the prompt and the answer together.
SMALL_GPT: dict[str, Any] = {"model_type": "gpt", "init": "scratch", "max_length": 128}


def _step(key: str, stage: str, label: str, kind: str, **config: Any) -> TemplateStepDef:
    return TemplateStepDef(key=key, stage=stage, label=label, kind=kind, config=config)


def _language_model() -> list[TemplateStepDef]:
    """A tokenizer and a small GPT trained on the ``text`` column: the model the next steps teach. The texts are not
    preprocessed, so the line break between a prompt and its answer is what the next steps see too."""
    return [
        _step("tokenizer", "tokenization", "Train a tokenizer", "tokenize"),
        _step("sft", "training", "Small GPT on the example answers", "train", **SMALL_GPT),
    ]


_TEXT_INPUTS = [
    TemplateInputDef(step=step, field=field, help="Example texts, in a text column.")
    for step, field in (("tokenizer", "corpus_path"), ("sft", "dataset_path"))
]

LIBRARY_TEMPLATES: list[TemplateDef] = [
    TemplateDef(
        id="preference_tuning",
        name="Preference tuning (DPO)",
        summary="Teach a language model from better and worse answers.",
        description=(
            "Train a small GPT on example answers, then teach it with direct preference optimization to prefer the "
            "better of two answers. Change the method to IPO, SimPO, ORPO or KTO in the last step."
        ),
        modality="text",
        tags=["gpt", "dpo", "preferences", "alignment"],
        chips=["Tokenizer", "Train", "DPO"],
        source="Pairs of answers",
        steps=[
            *_language_model(),
            _step("dpo", "finetuning", "Prefer the better answers (DPO)", "train", method="dpo", strategy_type="full"),
        ],
        inputs=[
            *_TEXT_INPUTS,
            TemplateInputDef(step="dpo", field="dataset", help="Rows with prompt, chosen and rejected."),
        ],
        provide="A JSONL file with the columns text, prompt, chosen and rejected.",
        estimate="Several minutes on the CPU for a small model",
    ),
    TemplateDef(
        id="rlhf",
        name="RLHF with PPO",
        summary="Example answers, a reward model, then PPO.",
        description=(
            "The three stages of reinforcement learning from human feedback: train on example answers, learn a reward "
            "model from people's preferences, then improve the language model against it with PPO. For feedback from "
            "a model (RLAIF), make the preferences with the Judge answers step of a data pipeline."
        ),
        modality="text",
        tags=["gpt", "rlhf", "rlaif", "ppo", "reward model", "alignment"],
        chips=["Train", "Reward", "PPO"],
        source="Pairs of answers",
        steps=[
            *_language_model(),
            _step(
                "reward",
                "finetuning",
                "Reward model from preferences",
                "train",
                method="reward_model",
                strategy_type="full",
            ),
            _step(
                "ppo",
                "finetuning",
                "Improve against the reward (PPO)",
                "train",
                method="ppo",
                reward_source="reward_model",
                strategy_type="full",
            ),
        ],
        inputs=[
            *_TEXT_INPUTS,
            TemplateInputDef(step="reward", field="dataset", help="Rows with prompt, chosen and rejected."),
            TemplateInputDef(step="ppo", field="dataset", help="Rows with a prompt."),
        ],
        provide="A JSONL file with the columns text, prompt, chosen and rejected.",
        estimate="About 10 minutes on the CPU for a small model",
    ),
    TemplateDef(
        id="reasoning_grpo",
        name="Correct answers with GRPO",
        summary="Reward right answers the model finds itself.",
        description=(
            "Train a small GPT on worked examples, then let it answer each question several times and reinforce the "
            "answers that are right (GRPO). Dr. GRPO, GSPO and RLOO are options of the last step."
        ),
        modality="text",
        tags=["gpt", "grpo", "reinforcement learning", "reasoning"],
        chips=["Tokenizer", "Train", "GRPO"],
        source="Questions with answers",
        steps=[
            *_language_model(),
            _step(
                "grpo",
                "finetuning",
                "Reinforce right answers (GRPO)",
                "train",
                method="grpo",
                reward_source="answer_match",
                strategy_type="full",
            ),
        ],
        inputs=[
            *_TEXT_INPUTS,
            TemplateInputDef(step="grpo", field="dataset", help="Rows with a prompt and the right answer."),
        ],
        provide="A JSONL file with the columns text, prompt and answer.",
        estimate="About 10 minutes on the CPU for a small model",
    ),
    TemplateDef(
        id="text_to_text",
        name="Text to text",
        summary="Turn one text into another with an encoder-decoder.",
        description="Train an encoder-decoder Transformer from Model Studio on pairs of texts, and score it with BLEU.",
        modality="text",
        tags=["model studio", "translation", "seq2seq"],
        chips=["Pairs", "Train", "Eval"],
        source="Pairs of texts",
        steps=[
            _step("graph", "model_graph", "Encoder-decoder graph", "model"),
            _step("train", "training", "Train", "train", model_type="graph", graph_task="seq2seq"),
            _step("evaluate", "evaluation", "Evaluate (BLEU, exact match)", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph with a source and a target input."),
            TemplateInputDef(step="train", field="dataset_path", help="Rows with source and target."),
        ],
        provide="A JSONL file with the columns source and target.",
        estimate="Several minutes on the CPU",
    ),
]

__all__ = ["LIBRARY_TEMPLATES"]
