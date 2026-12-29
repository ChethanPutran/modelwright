"""Scrapers of sites with texts: Wikipedia articles, arXiv abstracts, Project Gutenberg books and Open Library descriptions.

Each asks the site's own API or catalogue for the topic, through the core's polite HTTP client.
"""

from __future__ import annotations

import asyncio
import csv
import logging
import re
import time
from http import HTTPStatus
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import quote

from backend.core.engines.data_collection.progress import FETCHING
from backend.core.engines.data_collection.sources import (
    WIKIPEDIA_API,
    HttpError,
    SourceScraper,
    describe_error,
)

logger = logging.getLogger(__name__)

# Open Library: a work whose description is shorter than this is rejected.
_MIN_DESCRIPTION_CHARS = 150
# Topic words this short (or shorter) are ignored when the Gutenberg catalogue is searched.
_MAX_IGNORED_WORD_LEN = 2


class WikipediaScraper(SourceScraper):
    id, name, kind = "wikipedia", "Wikipedia", "encyclopedia"
    description = "Wikipedia articles (plain text)"
    min_chars = 500
    API = WIKIPEDIA_API

    async def collect(self) -> None:
        await self.report(activity=f'Searching Wikipedia for "{self.ctx.topic}"')
        data, _ = await self.http.request(
            self.API,
            as_json=True,
            params={
                "action": "query",
                "list": "search",
                "srsearch": self.ctx.topic,
                "srlimit": min(50, self.quota * 2),
                "format": "json",
            },
        )
        titles = [hit["title"] for hit in data.get("query", {}).get("search", [])]
        await self.report(f"Found {len(titles)} matching articles", found=len(titles), state=FETCHING)

        async def fetch(title: str) -> None:
            url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            await self.report(activity=f"Reading article: {title}", current_url=url)
            page, _ = await self.http.request(
                self.API,
                as_json=True,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                },
            )
            await self.report(inc_attempted=1)
            for p in page.get("query", {}).get("pages", {}).values():
                await self.add_document(p.get("extract", ""), {"title": p.get("title", title), "url": url}, url)

        await self.fetch_each(titles, fetch)


class ArxivScraper(SourceScraper):
    id, name, kind = "arxiv", "arXiv", "academic"
    description = "arXiv paper titles and abstracts"
    min_chars = 200
    API = "https://export.arxiv.org/api/query"
    NS: ClassVar[dict[str, str]] = {"a": "http://www.w3.org/2005/Atom"}

    async def collect(self) -> None:
        import xml.etree.ElementTree as ET

        await self.report(activity=f'Querying arXiv for papers on "{self.ctx.topic}"')
        text, _ = await self.http.request(
            self.API,
            params={
                "search_query": f'all:"{self.ctx.topic}"',
                "start": 0,
                "max_results": min(100, self.quota * 3),
                "sortBy": "relevance",
            },
        )
        entries = ET.fromstring(text).findall("a:entry", self.NS)
        await self.report(f"Found {len(entries)} papers", found=len(entries), state=FETCHING)

        def field(entry: ET.Element, name: str) -> str:
            node = entry.find(f"a:{name}", self.NS)
            return " ".join((node.text or "").split()) if node is not None else ""

        for entry in entries:
            if not await self.has_capacity():
                break
            title, url = field(entry, "title"), field(entry, "id")
            await self.report(activity=f"Reading abstract: {title[:90]}", current_url=url, inc_attempted=1)
            authors = [
                " ".join((a.findtext("a:name", "", self.NS)).split()) for a in entry.findall("a:author", self.NS)
            ]
            await self.add_document(
                f"{title}\n\n{field(entry, 'summary')}",
                {
                    "title": title,
                    "url": url,
                    "author": ", ".join(authors),
                    "published_date": field(entry, "published") or None,
                },
                url or title,
            )


def _gutenberg_mirror_urls(book_id: int) -> list[str]:
    digits = str(book_id)
    path = "0" if len(digits) == 1 else "/".join(digits[:-1])
    base = f"https://gutenberg.pglaf.org/{path}/{book_id}"
    return [f"{base}/{book_id}-0.txt", f"{base}/{book_id}.txt"]


def _strip_gutenberg_boilerplate(text: str) -> str:
    """Drop the Project Gutenberg license header and footer."""
    start = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", text, re.I)
    if start:
        text = text[start.end() :]
    end = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if end:
        text = text[: end.start()]
    return text.strip()


class GutenbergScraper(SourceScraper):
    """
    Searches with Gutendex (falls back to the official catalog feed) and
    downloads plain text from a Project Gutenberg mirror, as Gutenberg asks
    automated clients to do instead of crawling gutenberg.org.
    """

    id, name, kind = "gutenberg", "Project Gutenberg", "book"
    description = "Full public-domain books from Project Gutenberg"
    min_chars = 2000
    CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
    CATALOG_MAX_AGE = 7 * 24 * 3600

    async def _search_gutendex(self) -> list[dict[str, Any]]:
        data, _ = await self.http.request(
            "https://gutendex.com/books/",
            as_json=True,
            timeout=20,
            retries=1,
            params={"search": self.ctx.topic, "languages": "en"},
        )
        return [
            {
                "id": b["id"],
                "title": b.get("title", ""),
                "author": ", ".join(a.get("name", "") for a in b.get("authors", [])),
            }
            for b in data.get("results", [])
        ]

    async def _search_catalog(self) -> list[dict[str, Any]]:
        from backend.core.platform.config import settings

        cache = Path(settings.DATA_STORAGE_PATH) / "cache" / "pg_catalog.csv"
        if not cache.exists() or time.time() - cache.stat().st_mtime > self.CATALOG_MAX_AGE:

            async def progress(done: int, total: int | None) -> None:
                size = f" of {total / 1e6:.1f} MB" if total else ""
                await self.report(activity=f"Downloading Gutenberg catalog: {done / 1e6:.1f} MB{size}")

            await self.report(
                "Downloading the Gutenberg catalog (one-time, ~20 MB)",
                activity="Downloading Gutenberg catalog",
                current_url=self.CATALOG_URL,
            )
            await self.http.download(self.CATALOG_URL, cache, progress)

        await self.report(activity="Searching the Gutenberg catalog")
        return await asyncio.to_thread(self._scan_catalog, cache, self.ctx.topic)

    @staticmethod
    def _scan_catalog(path: Path, topic: str) -> list[dict[str, Any]]:
        keywords = [w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) > _MAX_IGNORED_WORD_LEN]
        results = []
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Type") != "Text" or row.get("Language") != "en":
                    continue
                haystack = " ".join(row.get(k, "") for k in ("Title", "Subjects", "Bookshelves")).lower()
                if keywords and all(k in haystack for k in keywords):
                    results.append(
                        {"id": int(row["Text#"]), "title": row.get("Title", ""), "author": row.get("Authors", "")}
                    )
        return results

    async def collect(self) -> None:
        await self.report(activity=f'Searching Project Gutenberg for books on "{self.ctx.topic}"')
        try:
            books = await self._search_gutendex()
        except Exception as exc:
            logger.debug("Gutendex search failed", exc_info=True)
            await self.report(
                f"Gutendex unavailable ({describe_error(exc)}); using the Gutenberg catalog", level="warning"
            )
            books = await self._search_catalog()
        await self.report(f"Found {len(books)} books", found=len(books), state=FETCHING)

        async def fetch(book: dict[str, Any]) -> None:
            await self.report(activity=f"Downloading book: {book['title'][:80]}")
            text = None
            for url in _gutenberg_mirror_urls(book["id"]):
                await self.report(current_url=url)
                try:
                    text, _ = await self.http.request(url, timeout=120)
                    break
                except HttpError as exc:
                    if exc.status != HTTPStatus.NOT_FOUND:
                        raise
            await self.report(inc_attempted=1)
            if text is None:
                await self.report(f"No plain-text edition for book {book['id']}", inc_rejected=1)
                return
            await self.add_document(
                _strip_gutenberg_boilerplate(text),
                {
                    "title": book["title"],
                    "author": book.get("author", ""),
                    "url": f"https://www.gutenberg.org/ebooks/{book['id']}",
                    "gutenberg_id": book["id"],
                },
                str(book["id"]),
            )

        await self.fetch_each(books[: self.quota * 2], fetch)


class OpenLibraryScraper(SourceScraper):
    id, name, kind = "openlibrary", "Open Library", "book"
    description = "Book descriptions from Open Library"
    min_chars = 250

    async def collect(self) -> None:
        await self.report(activity=f'Searching Open Library for "{self.ctx.topic}"')
        data, _ = await self.http.request(
            "https://openlibrary.org/search.json",
            as_json=True,
            params={
                "q": self.ctx.topic,
                "limit": min(100, self.quota * 4),
                "fields": "key,title,author_name,first_publish_year,subject",
            },
        )
        works = data.get("docs", [])
        await self.report(f"Found {len(works)} books", found=len(works), state=FETCHING)

        async def fetch(work: dict[str, Any]) -> None:
            title = work.get("title", "")
            url = f"https://openlibrary.org{work['key']}"
            await self.report(activity=f"Reading book record: {title[:80]}", current_url=url)
            details, _ = await self.http.request(f"{url}.json", as_json=True)
            await self.report(inc_attempted=1)
            description = details.get("description", "")
            if isinstance(description, dict):
                description = description.get("value", "")
            authors = work.get("author_name", [])
            subjects = (details.get("subjects") or work.get("subject") or [])[:15]
            content = f"Title: {title}\nAuthors: {', '.join(authors)}\nSubjects: {', '.join(subjects)}\n\n{description}"
            if len(description) < _MIN_DESCRIPTION_CHARS:
                await self.report(inc_rejected=1)
                return
            await self.add_document(
                content,
                {
                    "title": title,
                    "author": ", ".join(authors),
                    "url": url,
                    "published_date": work.get("first_publish_year"),
                },
                work["key"],
            )

        await self.fetch_each(works, fetch)


SCRAPERS = (WikipediaScraper, ArxivScraper, GutenbergScraper, OpenLibraryScraper)
