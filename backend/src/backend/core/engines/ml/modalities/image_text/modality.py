"""The image-text modality, as registered in `backend.core.engines.ml.modalities.MODALITIES`.

It has a featurizer, a reader (`data.read_pairs`) and a trainer (`train_vlm` of the `modelwright-vision` plugin, D24 phase 3) but no
supervised-array reader, so `load_dataset` stays empty and `data.load_dataset` skips it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

from .data import accepts
from .featurize import clean_pairs


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for image-text pairs: drop unusable rows, normalise captions, bound image size (the
    built-in engine; the modelwright-spark plugin adds the same as Spark jobs)."""
    return clean_pairs(
        dataset_path,
        output_dir,
        max_image_side=config.max_image_side,
        max_caption_chars=config.max_caption_chars,
        validation_split=config.validation_split,
        seed=config.seed,
        report=report,
    )


IMAGE_TEXT = Modality(
    name="image_text", label="Image and caption", accepts=accepts, featurize=featurize
)
