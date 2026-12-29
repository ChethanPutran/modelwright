"""Data collection settings: sources, limits and per-scraper options."""

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.core.engines.ml.hub import HubTokenMixin
from backend.core.platform.first_party import install_hint, provider


class BaseConfig(BaseModel):
    """Base configuration for scrapers"""
    num_workers: int = 4
    additional_params: dict[str, Any] | None = None


# What the legacy single `source` value expands to when `sources` is empty. Those of a plugin that is not installed are
# left out while at least one is here; "all" is every scraper but CHOSEN_BY_NAME.
SOURCE_ALIASES = {
    "web": ["wikipedia", "web"],
    "book": ["gutenberg", "openlibrary"],
    "books": ["gutenberg", "openlibrary"],
    "academic": ["arxiv"],
    "images": ["images"],
    "huggingface": ["huggingface"],
    "hf": ["huggingface"],
}
CHOSEN_BY_NAME = ("huggingface", "images")


class DataCollectionConfig(HubTokenMixin):
    """Data collection configuration model with built-in validation"""
    limit: int = Field(default=100, ge=1, le=10000)
    source: str = Field(default="web", description="Legacy single source; used when `sources` is empty")
    sources: list[str] = Field(
        default_factory=list,
        description="Scrapers to run together: ids of GET /data-collection/sources",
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

    def _expanded(self, here: list[str]) -> list[str]:
        """The scrapers the legacy `source` stands for."""
        name = self.source.lower()
        if name == "all":
            return [s for s in here if s not in CHOSEN_BY_NAME]
        wanted = SOURCE_ALIASES.get(name, [name])
        return [s for s in wanted if s in here] or wanted

    def resolved_sources(self) -> list[str]:
        """Scrapers to run: `sources` if given, else expanded from `source`."""
        from .sources import SCRAPER_CLASSES  # loads the HTTP packages, which a config does not need

        requested = self.sources or self._expanded(list(SCRAPER_CLASSES))
        missing = [s for s in requested if s not in SCRAPER_CLASSES]
        for name in missing:
            plugin = provider("scraper", name)
            if plugin is not None:
                raise ValueError(f"To collect from {plugin.provides['scraper'][name]}, {install_hint(plugin)}")
        if missing:
            raise ValueError(f"Unknown data source(s): {', '.join(missing)}. Available: {', '.join(SCRAPER_CLASSES)}")
        sources = list(dict.fromkeys(requested))
        alone = next((s for s in sources if SCRAPER_CLASSES[s].writes_dataset), None)
        if alone and len(sources) > 1:
            raise ValueError(f"The {alone} source writes a dataset and runs on its own, without other sources")
        return sources
