"""The video data type: clips in class folders, made into frames to train on."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities import Modality
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from modelwright_video.frames import sample_frames


def featurize(
    dataset_path: str,
    output_dir: Path,
    config: FeaturizeConfig,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """The featurize stage for video: an image folder of sampled frames (see `frames.py`)."""
    result = sample_frames(
        dataset_path,
        output_dir,
        frames_per_clip=config.frames_per_clip,
        frame_size=config.frame_size,
        report=report,
    )
    st = result["stats"]
    result["summary"] = f"{st['frames']} frames from {st['clips']} clips in {len(st['classes'])} classes"
    return result


# Training reads the featurized output with the image reader, so video needs no reader of its own.
VIDEO = Modality(name="video", label="Video", featurize=featurize)
