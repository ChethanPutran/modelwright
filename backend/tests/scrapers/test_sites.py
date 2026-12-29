"""The scrapers of sites with texts, on made-up answers of each site (no network)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from modelwright_scrapers.sites import GutenbergScraper

from backend.core.engines.data_collection.collector import CollectionResult, MultiSourceCollector
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.engines.data_collection.sources import HttpError, PoliteHttpClient
from backend.core.platform.config import settings

LONG = "Volcanoes form where magma reaches the surface of the Earth. " * 50
FEED = f"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1</id><title>Hot  rocks</title>
<summary>{LONG[:600]}</summary><published>2024-01-02</published><author><name>A. Author</name></author></entry></feed>"""
BOOK = f"licence text\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n{LONG}\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nmore"

Answers = Callable[[str, dict[str, Any]], Any]


async def _collect(monkeypatch: pytest.MonkeyPatch, source: str, answers: Answers) -> CollectionResult:
    async def request(self: PoliteHttpClient, url: str, **options: Any) -> tuple[Any, str]:
        return answers(url, options.get("params") or {}), url

    monkeypatch.setattr(PoliteHttpClient, "request", request)
    config = DataCollectionConfig(topic="volcanoes", sources=[source], limit=5, requests_per_second=20)
    return await MultiSourceCollector(config).run()


@pytest.mark.asyncio
async def test_wikipedia_reads_the_articles_it_finds(monkeypatch: pytest.MonkeyPatch) -> None:
    def answers(url: str, params: dict[str, Any]) -> Any:
        assert url == "https://en.wikipedia.org/w/api.php"
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "Mount Etna"}]}}
        return {"query": {"pages": {"1": {"title": "Mount Etna", "extract": LONG}}}}

    (doc,) = (await _collect(monkeypatch, "wikipedia", answers)).documents
    assert doc.source == "wikipedia" and doc.content == LONG.strip()
    assert doc.metadata["url"] == "https://en.wikipedia.org/wiki/Mount_Etna"


@pytest.mark.asyncio
async def test_arxiv_keeps_title_abstract_and_authors(monkeypatch: pytest.MonkeyPatch) -> None:
    (doc,) = (await _collect(monkeypatch, "arxiv", lambda url, params: FEED)).documents
    assert doc.content.startswith("Hot rocks\n\nVolcanoes form")
    assert (doc.metadata["author"], doc.metadata["published_date"]) == ("A. Author", "2024-01-02")


@pytest.mark.asyncio
async def test_gutenberg_falls_back_to_its_catalogue_and_drops_the_licence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", str(tmp_path))
    rows = ["Text#,Type,Title,Language,Authors,Subjects,Bookshelves", "123,Text,On volcanoes,en,B. Writer,Geology,"]

    async def download(self: PoliteHttpClient, url: str, path: Path, progress: Any) -> None:
        assert url == GutenbergScraper.CATALOG_URL
        path.parent.mkdir(parents=True)
        path.write_text("\n".join([*rows, "124,Text,Cooking,en,C. Cook,Food,"]), encoding="utf-8")

    def answers(url: str, params: dict[str, Any]) -> Any:
        if "gutendex" in url:
            raise HttpError(url, 503)
        if url.endswith("-0.txt"):
            raise HttpError(url, 404)
        assert url == "https://gutenberg.pglaf.org/1/2/123/123.txt"
        return BOOK

    monkeypatch.setattr(PoliteHttpClient, "download", download)
    (doc,) = (await _collect(monkeypatch, "gutenberg", answers)).documents
    assert doc.content == LONG.strip() and doc.metadata["gutenberg_id"] == 123


@pytest.mark.asyncio
async def test_open_library_skips_books_without_a_real_description(monkeypatch: pytest.MonkeyPatch) -> None:
    works = [{"key": f"/works/{n}", "title": f"Book {n}", "author_name": ["D. Doe"]} for n in (1, 2)]

    def answers(url: str, params: dict[str, Any]) -> Any:
        if url.endswith("search.json"):
            return {"docs": works}
        return {"description": {"value": LONG[:400]} if "/works/1" in url else "short"}

    result = await _collect(monkeypatch, "openlibrary", answers)
    (doc,) = result.documents
    assert doc.metadata["title"] == "Book 1" and "D. Doe" in doc.content
    assert result.per_source[0]["rejected"] == 1
