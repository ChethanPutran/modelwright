"""Pipeline templates for Model Studio graphs on text pairs. The samples (``core/features/samples``) fill them with generated data."""

from __future__ import annotations

from typing import Any

from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef, TemplateStepDef


def _step(key: str, stage: str, label: str, kind: str, **config: Any) -> TemplateStepDef:
    return TemplateStepDef(key=key, stage=stage, label=label, kind=kind, config=config)


LIBRARY_TEMPLATES: list[TemplateDef] = [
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
