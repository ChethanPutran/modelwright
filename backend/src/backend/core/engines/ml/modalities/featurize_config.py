"""Settings of the featurize stage: turn raw data of a modality into what a trainer reads."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

# Data types whose featurizer can run as Spark jobs (D24 phase 6b); the others have one engine.
SPARK_MODALITIES: tuple[str, ...] = ("image_text",)
FeaturizeEngine = Literal["pandas", "pyspark"]


class FeaturizeConfig(BaseModel):
    engine: FeaturizeEngine = Field(
        default="pandas",
        description="pandas (one process) or pyspark (Spark jobs; for the data types that support it: image_text)",
    )
    spark_cores: int = Field(default=0, ge=0, le=512, description="PySpark local mode: worker threads (0 = all cores)")
    spark_memory_gb: float = Field(default=0, ge=0, le=1024, description="PySpark: driver memory in GB (0 = Spark's default)")
    modality: str = Field(
        default="timeseries", description="Data type to featurize (see ml.modalities; those with a featurizer)"
    )
    dataset_path: str = Field(default="", description="Raw data: a file or folder, or an upstream step's output")
    output_path: str = Field(default="", description="Output folder (empty = under the data folder)")
    # Tabular (modality "tabular"): statistics of the feature columns are fitted on the train split only.
    validation_split: float = Field(
        default=0.2, ge=0, lt=1, description="Share of rows held out; the statistics never see them (same rule as training)"
    )
    # Text (modality "text"): fits a tokenizer on the train split (the same engine as the Tokenization step).
    tokenizer_type: str = Field(default="bpe", description="Tokenizer to fit on the train split (bpe, wordpiece, unigram)")
    vocab_size: int = Field(default=8000, ge=100, le=200000, description="Vocabulary size of the tokenizer")
    min_frequency: int = Field(default=2, ge=1, description="Minimum pair frequency for merges")
    lowercase: bool = Field(default=False, description="Lowercase text before tokenizing")
    text_field: str = Field(default="", description="Field holding the text (default: content/text)")
    # Time series (modality "timeseries"); a new featurizer adds its fields below, and the catalog shows them with
    # showWhen {"modality": [...]}.
    target_column: str = Field(default="", description="Column to predict (empty = the last numeric column; tabular: the last column)")
    time_column: str = Field(
        default="", description="Column that orders the rows (empty = rows are already in time order)"
    )
    window_size: int = Field(default=24, ge=2, le=4096, description="Past steps each row sees")
    horizon: int = Field(default=1, ge=1, le=1024, description="How many steps after the window to predict")
    horizon_steps: int = Field(
        default=1,
        ge=1,
        le=256,
        description="Consecutive steps to predict from the horizon on (1 = one 'target' column; "
        "more = columns target__h1..target__hN)",
    )
    stride: int = Field(default=1, ge=1, le=4096, description="Steps between window starts")
    # Image (modality "image"): an image folder root/<class>/<image> in, uniform square PNGs out.
    image_size: int = Field(default=64, ge=8, le=1024, description="Side of the square every image is resized to, px")
    grayscale: bool = Field(default=False, description="Save one channel instead of RGB")
    augment_copies: int = Field(default=0, ge=0, le=10, description="Augmented copies written next to each image")
    flip: bool = Field(default=True, description="Augmented copies may be mirrored left to right")
    rotate_degrees: float = Field(default=0.0, ge=0, le=45, description="Augmented copies turn by up to this angle")
    seed: int = Field(default=0, ge=0, description="Fixes the augmentation, so a rerun writes the same images")
    # Image-text (modality "image_text"): clean an image-caption dataset (also uses validation_split and seed).
    max_image_side: int = Field(default=512, ge=32, le=2048, description="Longest side an image is scaled down to, px")
    max_caption_chars: int = Field(default=500, ge=16, le=5000, description="Captions are cut to this many characters")
    # Video-text (modality "video_text"): clips over this length are dropped (also uses the caption, split and seed fields).
    max_video_seconds: float = Field(default=30.0, gt=0, le=3600, description="Longest clip kept, in seconds")
    # Audio-text (modality "audio_text"): clips over this length are dropped; transcripts are cut like captions.
    max_audio_seconds: float = Field(default=30.0, gt=0, le=3600, description="Longest clip kept, in seconds")
    max_transcript_chars: int = Field(default=1000, ge=16, le=20000, description="Transcripts are cut to this many characters")
    # Multimodal (modality "multimodal"): parts are cleaned by kind (image: max_image_side, audio: max_audio_seconds,
    # text and target: max_caption_chars).
    multimodal_rows: Literal["all", "one_image_and_text"] = Field(
        default="all",
        description="Rows kept: all, or only those a vision-language model can train on (one image and text parts)",
    )
    # Audio (modality "audio"): root/<class>/<clip>.wav -> one log-mel spectrogram image per clip.
    sample_rate: int = Field(default=16000, ge=1000, le=96000, description="Rate every clip is resampled to (Hz)")
    n_mels: int = Field(default=64, ge=8, le=256, description="Mel bands: the spectrogram's height")
    clip_seconds: float = Field(
        default=1.0, gt=0, le=60, description="Clips are trimmed or zero-padded to this length (sets the width)"
    )
    # Point cloud (modality "point_cloud"): n_points per cloud and radial_bins of its distance histogram; graph (modality
    # "graph") reuses radial_bins as the number of degree-histogram bins.
    n_points: int = Field(default=1024, ge=16, le=65536, description="Points every cloud is resampled to")
    radial_bins: int = Field(default=8, ge=2, le=64, description="Histogram bins of distances (clouds) or degrees (graphs)")
    # Video (modality "video"): sampled frames become an image folder (see ml/modalities/video/frames.py).
    frames_per_clip: int = Field(default=8, ge=1, le=256, description="Evenly spaced frames sampled from each clip")
    frame_size: int = Field(default=112, ge=8, le=1024, description="Side of the square frames written (pixels)")

    @model_validator(mode="after")
    def _engine_fits_the_data_type(self) -> "FeaturizeConfig":
        if self.engine == "pyspark" and self.modality not in SPARK_MODALITIES:
            raise ValueError(
                f"The PySpark engine cleans {', '.join(SPARK_MODALITIES)} data; '{self.modality}' runs on one process"
            )
        return self
