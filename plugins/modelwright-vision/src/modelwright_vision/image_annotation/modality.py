"""The image-annotation data type: pictures with labelled boxes.

A featurizer and a reader (`data.read_images`); no array reader and no trainer yet (`trainable=False`)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from modelwright_vision.image_annotation.data import accepts
from modelwright_vision.image_annotation.featurize import clean_annotations


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for annotated images: drop unusable rows and boxes, clip boxes, bound image size."""
    return clean_annotations(
        dataset_path,
        output_dir,
        max_image_side=config.max_image_side,
        validation_split=config.validation_split,
        seed=config.seed,
        report=report,
    )


IMAGE_ANNOTATION = Modality(
    name="image_annotation", label="Image and boxes", trainable=False, accepts=accepts, featurize=featurize
)
