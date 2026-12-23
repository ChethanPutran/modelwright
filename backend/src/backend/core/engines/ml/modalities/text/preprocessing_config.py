"""Text preprocessing stage config: the single source of its defaults and limits."""

from typing import Any

from pydantic import BaseModel, Field

# The engine a preprocessing step runs on (D23 §10.1): "pandas" (built in) or one a plugin registers in
# ml/processing_engines.py (pyspark: modelwright-spark), checked when the step runs.
ENGINE_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"


class PreprocessingConfig(BaseModel):
    """Preprocessing configuration model"""
    engine: str = Field(
        default="pandas", pattern=ENGINE_PATTERN, description="pandas (one process) or an engine a plugin adds (pyspark)"
    )
    # Settings of the pyspark engine (modelwright-spark plugin), kept here so saved pipelines stay valid without it.
    spark_cores: int = Field(default=0, ge=0, le=512, description="PySpark local mode: worker threads (0 = all cores)")
    spark_memory_gb: float = Field(default=0, ge=0, le=1024, description="PySpark: driver memory in GB (0 = Spark's default)")
    clean_method: str = Field(default="standard", description="Cleaning method (standard/advanced)")
    dedup_threshold: float = Field(default=0.9, ge=0, le=1, description="Deduplication threshold")
    extract_entities: bool = Field(default=True, description="Extract named entities")
    extract_keywords: bool = Field(default=True, description="Extract keywords")
    normalize_text: bool = Field(default=True, description="Normalize text")
    remove_stopwords: bool = Field(default=False, description="Remove stopwords (hurts language modelling)")
    min_doc_length: int = Field(default=50, ge=0, description="Minimum document length (characters)")
    max_doc_length: int = Field(default=10000, le=100000, description="Maximum document length")
    language: str = Field(default="en", description="Document language")
    output_format: str = Field(default="parquet", description="Output format (parquet/csv/json)")
    input_path: str = Field(default="", description="Path to input data")
    output_path: str = Field(default="", description="Where to save processed data (default: DATA_STORAGE_PATH/processed/<job id>)")
    lowercase: bool = Field(default=False, description="Lowercase the text")
    remove_urls: bool = Field(default=True, description="Remove URLs and e-mail addresses")
    chunk_size_words: int = Field(default=200, ge=0, le=5000, description="Split documents into chunks of this many words (0 = no chunking)")
    chunk_overlap_words: int = Field(default=20, ge=0, le=1000, description="Words shared by consecutive chunks")
    validation_split: float = Field(default=0.1, ge=0, le=0.5, description="Fraction of documents held out for validation")
    test_split: float = Field(default=0.0, ge=0, le=0.4, description="Fraction of documents held out for evaluation only (0 = none)")
    text_field: str = Field(default="", description="Field holding the text (default: content/text)")
    additional_params: dict[str, Any] = Field(default_factory=dict, description="Additional parameters for preprocessing")
    metrics: dict[str, Any] = Field(default_factory=dict, description="Metrics collected during preprocessing")
