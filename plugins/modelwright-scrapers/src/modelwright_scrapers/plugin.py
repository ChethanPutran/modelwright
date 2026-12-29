"""The plugin's entry point (group ``modelwright.plugins``): scrapers of the Data collection step, under the ids they had in
the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_scrapers.image_scraper import ImageScraper
from modelwright_scrapers.sites import SCRAPERS


def register(context: PluginContext) -> None:
    for scraper in (*SCRAPERS, ImageScraper):
        context.register_scraper(scraper)
