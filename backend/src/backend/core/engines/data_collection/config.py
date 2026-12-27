"""Data collection settings: sources, limits and per-scraper options."""

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.core.engines.ml.hub import HubTokenMixin


class BaseConfig(BaseModel):
    """Base configuration for scrapers"""
    num_workers: int = 4
    additional_params: dict[str, Any] | None = None


# Scrapers that can run in one collection job (see sources.py).
AVAILABLE_SOURCES = ("wikipedia", "arxiv", "web", "gutenberg", "openlibrary", "huggingface", "images")

# What the legacy single `source` value expands to when `sources` is empty.
SOURCE_ALIASES = {
    "web": ["wikipedia", "web"],
    "book": ["gutenberg", "openlibrary"],
    "books": ["gutenberg", "openlibrary"],
    "academic": ["arxiv"],
    "all": [s for s in AVAILABLE_SOURCES if s not in {"huggingface", "images"}],  # chosen explicitly
    "images": ["images"],
    "huggingface": ["huggingface"],
    "hf": ["huggingface"],
}


class DataCollectionConfig(HubTokenMixin):
    """Data collection configuration model with built-in validation"""
    limit: int = Field(default=100, ge=1, le=10000)
    source: str = Field(default="web", description="Legacy single source; used when `sources` is empty")
    sources: list[str] = Field(
        default_factory=list,
        description=f"Scrapers to run together. Any of: {', '.join(AVAILABLE_SOURCES)}",
    )
    topic: str = Field(default="", description="Topic or query")
    timeout: int = Field(default=15, ge=1, le=120, description="Per-request timeout (seconds)")
    max_depth: int = Field(default=1, ge=1, le=5, description="Web crawl depth (1 = search results only)")
    max_concurrency: int = Field(default=3, ge=1, le=16, description="Parallel requests per scraper")
    requests_per_second: float = Field(default=2.0, gt=0, le=20, description="Rate limit per scraper")
    hf_dataset: str = Field(default="", description="Hugging Face dataset id, e.g. 'stanfordnlp/imdb' (empty = search the Hub for the topic)")
    hf_config: str = Field(default="", description="Dataset configuration (subset); empty = the first one")
    hf_split: str = Field(default="train", description="Split to import")
    hf_text_field: str = Field(default="", description="Column holding the text; empty = the longest text column")
    hub_token: str = Field(
        default="",
        description="secret://NAME holding a Hugging Face token, for a gated or private dataset you may read. The "
        "secret must be allowed for the Data collection stage",
    )
    image_pages: list[str] = Field(
        default_factory=list,
        description="Images source: pages to read images and captions from (empty = search Wikimedia Commons)",
    )
    allow_unlicensed: bool = Field(
        default=False, description="Images source: also keep images with no stated licence (you answer for the rights)"
    )
    min_image_side: int = Field(default=128, ge=16, le=4096, description="Images source: smallest side kept (pixels)")
    max_image_bytes: int = Field(
        default=5_000_000, ge=10_000, le=50_000_000, description="Images source: largest download kept (bytes)"
    )
    image_filter: str = Field(
        default="default", description="Images source: safety filter run on every image ('default' or 'nsfw')"
    )
    additional_params: dict[str, Any] = Field(default_factory=dict)
    scraper_config: BaseConfig = Field(description="Configuration for the scraper to use in data collection",
                                       default_factory=BaseConfig)

    @field_validator("sources", mode="before")
    @classmethod
    def _split_sources(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [part for part in value.split(",")]
        return [str(v).strip().lower() for v in value if str(v).strip()]

    @field_validator("image_pages", mode="before")
    @classmethod
    def _split_pages(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = re.split(r"[\s,]+", value)
        pages = [str(v).strip() for v in value if str(v).strip()]
        bad = [p for p in pages if not p.lower().startswith(("http://", "https://"))]
        if bad:
            raise ValueError(f"Image pages must be http(s) URLs: {', '.join(bad)}")
        return pages

    def resolved_sources(self) -> list[str]:
        """Scrapers to run: `sources` if given, else expanded from `source`."""
        requested = self.sources or SOURCE_ALIASES.get(self.source.lower(), [self.source.lower()])
        unknown = [s for s in requested if s not in AVAILABLE_SOURCES]
        if unknown:
            raise ValueError(
                f"Unknown data source(s): {', '.join(unknown)}. Available: {', '.join(AVAILABLE_SOURCES)}"
            )
        sources = list(dict.fromkeys(requested))
        if "images" in sources and len(sources) > 1:
            raise ValueError("The images source writes an image dataset and runs on its own, without other sources")
        return sources
