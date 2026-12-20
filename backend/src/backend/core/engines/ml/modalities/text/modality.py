"""The text modality, as registered in `backend.core.engines.ml.modalities.MODALITIES`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality

from .evaluate import evaluate_language_model, load_model_any
from .models import latency_ms, swap_conv1d
from .tokenizer import train_tokenizer


def _evaluate(model_path: str, dataset_path: str, max_batches: int = 10) -> dict[str, Any]:
    return evaluate_language_model(model_path, dataset_path, max_batches=max_batches)


def _featurize(
    dataset_path: str, output_dir: Path, config: Any, report: Callable[[float, str], None] | None = None
) -> dict[str, Any]:
    """The featurize stage for text: a tokenizer fitted on the train split only (D22 §6.3). The data passes through
    unchanged as ``output_path``; the fitted tokenizer is ``tokenizer_path`` and carries its own contract (vocabulary)."""
    result = train_tokenizer(
        dataset_path,
        output_dir / "tokenizer",
        tokenizer_type=config.tokenizer_type,
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        text_field=config.text_field or None,
        lowercase=config.lowercase,
        report=report,
    )
    st = result["stats"]
    return {
        "output_path": dataset_path,
        "tokenizer_path": result["output_path"],
        "stats": {**st, "fit_on": "train"},
        "summary": f"{st['tokenizer_type']} tokenizer fitted on the train split, vocab {st['vocab_size']}",
    }


TEXT = Modality(
    name="text",
    label="Text",
    load_model=load_model_any,
    probe_latency_ms=latency_ms,
    prepare_for_quantization=swap_conv1d,
    evaluate=_evaluate,
    featurize=_featurize,
    comparison_metric="perplexity",
)
