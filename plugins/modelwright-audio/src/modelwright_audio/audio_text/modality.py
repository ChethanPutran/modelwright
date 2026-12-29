"""The audio-text data type.

A featurizer and a reader (`data.read_pairs`); no array reader and no trainer yet (`trainable=False`)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from modelwright_audio.audio_text.data import accepts
from modelwright_audio.audio_text.featurize import clean_pairs


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for audio-text pairs: drop unusable rows and over-long clips, normalise transcripts."""
    return clean_pairs(
        dataset_path,
        output_dir,
        max_audio_seconds=config.max_audio_seconds,
        max_transcript_chars=config.max_transcript_chars,
        validation_split=config.validation_split,
        seed=config.seed,
        report=report,
    )


AUDIO_TEXT = Modality(
    name="audio_text", label="Audio and transcript", trainable=False, accepts=accepts, featurize=featurize
)
