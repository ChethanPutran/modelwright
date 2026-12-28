"""The video-text modality, as registered in `backend.core.engines.ml.modalities.MODALITIES`.

Like image-text it has a featurizer and a reader (`data.read_pairs`) and no array reader. A Model Studio graph with a
video input trains on it with the `seq2seq` program (the `video_question_answerer` template)."""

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
    """The featurize stage for video-text pairs: drop unusable rows and over-long clips, normalise captions."""
    return clean_pairs(
        dataset_path,
        output_dir,
        max_video_seconds=config.max_video_seconds,
        max_caption_chars=config.max_caption_chars,
        validation_split=config.validation_split,
        seed=config.seed,
        report=report,
    )


VIDEO_TEXT = Modality(
    name="video_text", label="Video and caption", accepts=accepts, featurize=featurize
)
