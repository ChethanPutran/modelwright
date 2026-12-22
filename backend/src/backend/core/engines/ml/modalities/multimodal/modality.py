"""The multimodal modality, as registered in `backend.core.engines.ml.modalities.MODALITIES`.

A featurizer, a reader (`data.read_examples`) and, through `pairs.vlm_pairs`, the `hf-vlm` trainer for examples of one
image plus text; no array reader."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

from .data import accepts
from .featurize import clean_examples


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for typed-part examples: clean every part, drop unusable rows, split by image."""
    return clean_examples(
        dataset_path,
        output_dir,
        max_image_side=config.max_image_side,
        max_text_chars=config.max_caption_chars,
        max_audio_seconds=config.max_audio_seconds,
        validation_split=config.validation_split,
        seed=config.seed,
        rows_kept=config.multimodal_rows,
        report=report,
    )


MULTIMODAL = Modality(name="multimodal", label="Image, audio and text parts", accepts=accepts, featurize=featurize)
