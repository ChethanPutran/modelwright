"""Configuration of the batch inference stage (single source of defaults and limits)."""

from typing import Any

from pydantic import BaseModel, Field

from backend.core.engines.ml.hub import HubTokenMixin


class BatchInferenceConfig(HubTokenMixin):
    model_path: str = Field(default="", description="A trained, fine-tuned or optimized model (from upstream)")
    dataset_path: str = Field(default="", description="Rows, images or texts to run the model on (from upstream)")
    max_rows: int = Field(default=1000, ge=0, le=1_000_000, description="Rows to process (0 = all)")
    batch_size: int = Field(default=32, ge=1, le=1024, description="Rows per forward pass")
    top_k: int = Field(default=3, ge=1, le=20, description="Classes listed per prediction (classifiers)")
    prompt_words: int = Field(
        default=32, ge=1, le=512, description="Words of each text used as the prompt (language models)"
    )
    max_new_tokens: int = Field(default=40, ge=1, le=512, description="Tokens generated per prompt (language models)")
    temperature: float = Field(
        default=0.0, ge=0, le=2, description="0 = greedy, so runs repeat exactly (language models)"
    )
    text_field: str = Field(default="", description="Field holding the text in JSON records (empty = detect)")
    prompt: str = Field(
        default="", max_length=500, description="Vision-language models: the question asked of every image (empty = the one the model was trained with)"
    )
    output_path: str = Field(default="", description="Where predictions.jsonl is written (default: a new folder)")
    results: dict[str, Any] = Field(default_factory=dict)
