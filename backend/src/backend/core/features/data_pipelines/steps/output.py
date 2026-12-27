"""The output step: names the dataset a build writes and its format. Planning it checks the settings against its
input; ``core/features/data_pipelines/writer.py`` writes the files during a build."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt
from backend.core.features.data_pipelines.steps.sources import parquet_available

FORMAT_LABELS = {
    "image_folder": "Image folder",
    "image_text": "Image-text pairs",
    "audio_folder": "Audio folder",
    "audio_text": "Audio-transcript pairs",
    "csv": "CSV",
    "jsonl": "JSON Lines",
    "parquet": "Parquet",
}
CAPTION_COLUMN = "caption"  # what an image-text dataset pairs with each image (D24 §3)
TRANSCRIPT_COLUMN = "transcript"  # and an audio-text dataset with each clip
AUDIO_FORMATS = ("audio_folder", "audio_text")


class OutputSettings(StepSettings):
    dataset: str = Field(
        default="",
        max_length=120,
        description="Building again with the same name adds a version of that dataset",
        json_schema_extra={"label": "Dataset", "type": "text"},
    )
    format: Literal["image_folder", "image_text", "audio_folder", "audio_text", "csv", "jsonl", "parquet"] = Field(
        default="image_folder",
        description=(
            "Image folder: one folder per label plus manifest.csv; Image-text pairs: images/ plus manifest.jsonl with "
            "each image's caption; Audio folder: one folder of WAV clips per label; Audio-transcript pairs: audio/ "
            "plus manifest.jsonl; tables keep images under images/ and clips under audio/"
        ),
        json_schema_extra={
            "label": "Format",
            "type": "select",
            "options": [
                opt("image_folder", FORMAT_LABELS["image_folder"]),
                opt("image_text", FORMAT_LABELS["image_text"]),
                opt("audio_folder", FORMAT_LABELS["audio_folder"]),
                opt("audio_text", FORMAT_LABELS["audio_text"]),
                opt("csv", FORMAT_LABELS["csv"]),
                opt("jsonl", FORMAT_LABELS["jsonl"]),
                opt(
                    "parquet",
                    FORMAT_LABELS["parquet"],
                    None if parquet_available() else "Needs pyarrow (not installed)",
                ),
            ],
        },
    )


def run_output(node_id: str, s: OutputSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if not s.dataset.strip():
        raise StepError("Name the dataset to write", node_id, "dataset")
    if s.format == "parquet" and not parquet_available():
        raise StepError("Parquet needs pyarrow, which is not installed; choose another format", node_id, "format")
    if s.format == "image_folder" and any(row.image is None for row in rows):
        raise StepError("An image folder needs an image in every row; choose a table format", node_id, "format")
    if s.format == "image_text":
        if any(row.image is None for row in rows):
            raise StepError("Image-text pairs need an image in every row; choose a table format", node_id, "format")
        missing = sum(1 for row in rows if not str(row.fields.get(CAPTION_COLUMN) or "").strip())
        if missing:
            raise StepError(
                f"{missing:,} of {len(rows):,} rows have no '{CAPTION_COLUMN}'; add a 'Caption images' step",
                node_id,
                "format",
            )
    if s.format in AUDIO_FORMATS and any(row.audio is None for row in rows):
        raise StepError("An audio dataset needs a clip in every row; choose a table format", node_id, "format")
    if s.format == "audio_text":
        missing = sum(1 for row in rows if not str(row.fields.get(TRANSCRIPT_COLUMN) or "").strip())
        if missing:
            raise StepError(f"{missing:,} of {len(rows):,} rows have no '{TRANSCRIPT_COLUMN}'", node_id, "format")
    images = any(row.image is not None for row in rows)
    clips = any(row.audio is not None for row in rows)
    label = FORMAT_LABELS[s.format] + (" + images" if images and s.format not in ("image_folder", "image_text") else "")
    label += " + audio" if clips and s.format not in AUDIO_FORMATS else ""
    return StepResult(rows, outputs=label)


STEPS = [
    StepDef(
        id="write_dataset",
        name="Write dataset",
        category="output",
        icon="datasets",
        description="Writes the result as a new dataset version.",
        settings=OutputSettings,
        run=run_output,
        summary=lambda s: s.dataset or "not named",
    ),
]
