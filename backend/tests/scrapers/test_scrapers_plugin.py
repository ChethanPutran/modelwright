"""What the scrapers plugin provides, and what the platform says without it."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from first_party_plugins import without_plugin_entries
from modelwright_scrapers.image_scraper import ImageScraper
from modelwright_scrapers.sites import SCRAPERS

from backend.api.routes.data_collection import get_available_sources
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.pipeline.engine.stage_catalog import stage_catalog
from backend.core.platform.first_party import FIRST_PARTY

HINT = "install or enable the Site scrapers plugin on the Plugins screen"
MOVED = {s.id: s.name for s in (*SCRAPERS, ImageScraper)}


def _sources() -> tuple[dict[str, dict[str, Any]], list[str]]:
    fields = next(s for s in stage_catalog() if s["id"] == "data_collection")["fields"]
    field = next(f for f in fields if f["key"] == "sources")
    return {o["value"]: o for o in field["options"]}, field["default"]


def _resolved(**values: Any) -> list[str]:
    return DataCollectionConfig(topic="x", **values).resolved_sources()


def test_what_moved_is_named_in_the_first_party_list() -> None:
    assert next(p for p in FIRST_PARTY if p.name == "scrapers").provides == {"scraper": MOVED}
    options, default = _sources()
    assert not any(o.get("disabled") for o in options.values()) and default == ["wikipedia", "arxiv", "web"]
    listed = {s["name"]: s["description"] for s in asyncio.run(get_available_sources()).items}
    assert set(MOVED) < set(listed) and all(listed.values())


def test_without_the_plugin_the_platform_names_it() -> None:
    with without_plugin_entries("scraper"):
        options, default = _sources()
        assert all(options[name]["disabled"] and options[name]["note"] == HINT for name in MOVED)
        assert not options["web"].get("disabled") and default == ["web"]
        with pytest.raises(ValueError, match=HINT):
            _resolved(sources=["wikipedia", "web"])
        with pytest.raises(ValueError, match=HINT):
            _resolved(source="books")
        assert _resolved() == ["web"] == _resolved(source="all")  # what is here of a named group
