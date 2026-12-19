"""
Source scrapers that run together in one data collection job.

Each scraper searches its source for the topic, fetches items, and reports
live status through the shared ``CollectionTracker``:

    wikipedia    encyclopedia  Wikipedia API search + plain-text article extracts
    arxiv        academic      arXiv API: paper titles + abstracts
    web          web           sources cited by Wikipedia on the topic, then related links (max_depth)
    gutenberg    book          Gutendex/catalog search + full book text from a mirror
    openlibrary  book          Open Library search + work descriptions

Crawling is polite: per-scraper rate limit and concurrency cap, retries with
backoff on 429/5xx, robots.txt checks for general web pages, and a
descriptive User-Agent.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import ipaddress
import logging
import re
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any, ClassVar
from urllib import robotparser
from urllib.parse import quote, urljoin, urlparse

import aiohttp
import yarl
from aiohttp.abc import AbstractResolver, ResolveResult
from bs4 import BeautifulSoup

from .base import Document
from .progress import CANCELLED, DONE, FAILED, FETCHING, PAUSED, SEARCHING, STOPPED, WAITING, CollectionTracker

logger = logging.getLogger(__name__)

USER_AGENT = "LLMFineTuningPlatform-DataCollector/1.0 (dataset research; contact: site owner)"
BROWSER_ACCEPT = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"

# Topic words this short (or shorter) are ignored as keywords.
_MAX_IGNORED_WORD_LEN = 2
# topic_stems: only words longer than this lose a plural suffix, and no stem gets shorter than it.
_MIN_STEM_LEN = 4
# topic_stems: words longer than this also lose their last letter ("volcanic" -> "volcani").
_TRIM_WORD_LEN = 6
# extract_main_text: a text block shorter than this is navigation noise; a page whose kept blocks add up to less
# than MIN_MAIN_TEXT_CHARS falls back to all of its text.
_MIN_BLOCK_CHARS = 30
_MIN_MAIN_TEXT_CHARS = 300
# Open Library: a work whose description is shorter than this is rejected.
_MIN_DESCRIPTION_CHARS = 150

EXCLUDED_DOMAINS = (
    "facebook.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "reddit.com",
    "pinterest.com",
    "tumblr.com",
    "linkedin.com",
    "youtube.com",
    "tiktok.com",
    "amazon.",
    "ebay.",
    "aliexpress.",
    "walmart.com",
    "indiamart.com",
    "bing.com",
    "microsoft.com/bing",
)
# Citation indexes, paywalls and catalogues: rarely readable article text.
SEED_EXCLUDED_HOSTS = (
    "doi.org",
    "scixplorer.org",
    "adsabs.harvard.edu",
    "books.google",
    "hdl.handle.net",
    "worldcat.org",
    "jstor.org",
    "id.loc.gov",
    "viaf.org",
    "wikidata.org",
    "wikipedia.org",
    "wikimedia.org",
    "scholar.google",
    "semanticscholar.org",
    "api.semanticscholar.org",
    "bibcode",
    "zenodo.org",
    "osti.gov",
)
EXCLUDED_EXTENSIONS = (
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".mp4",
    ".mp3",
    ".zip",
    ".exe",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
)


# ---------------------------------------------------------------------------
# HTTP helper: rate limit, concurrency cap, retries
# ---------------------------------------------------------------------------


def describe_error(exc: BaseException) -> str:
    """Readable error text; timeouts and some network errors have no message."""
    if isinstance(exc, asyncio.TimeoutError):
        return "timed out"
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text and not isinstance(exc, HttpError) else (text or type(exc).__name__)


class ScraperStopped(BaseException):
    """Raised inside a scraper when the user stops it (or its step).

    A BaseException so that broad `except Exception` blocks in scrapers
    don't swallow it.
    """


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int) -> None:
        super().__init__(f"HTTP {status} for {url}")
        self.status = status


class BlockedAddressError(aiohttp.ClientConnectionError):
    """A URL points at a private, loopback, link-local or otherwise non-public address (SSRF guard, ISS-0023)."""


def is_public_address(address: str) -> bool:
    """True for globally routable unicast addresses; false for private, loopback, link-local (169.254.169.254
    cloud metadata), shared (100.64/10), reserved, multicast and unspecified ones."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


class PublicOnlyResolver(AbstractResolver):
    """DNS resolver that drops non-public addresses, so a hostname cannot lead a scraper into the local network."""

    def __init__(self) -> None:
        self._inner = aiohttp.ThreadedResolver()

    async def resolve(self, host: str, port: int = 0, family: socket.AddressFamily = socket.AF_INET) -> list[ResolveResult]:
        results = await self._inner.resolve(host, port, family)
        public = [r for r in results if is_public_address(r["host"])]
        if not public:
            raise BlockedAddressError(f"{host} resolves only to non-public addresses; scrapers do not fetch those")
        return public

    async def close(self) -> None:
        await self._inner.close()


def _check_literal_host(url: Any) -> None:
    """IP-literal hosts skip the resolver, so they are checked here."""
    host = (url.host or "").strip("[]")
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return  # a name: the resolver checks it
    if not is_public_address(host):
        raise BlockedAddressError(f"{url} points at a non-public address; scrapers do not fetch those")


async def _refuse_private_literal(
    _session: aiohttp.ClientSession, _ctx: Any, params: aiohttp.TraceRequestStartParams
) -> None:
    _check_literal_host(params.url)


async def _refuse_private_redirect(
    _session: aiohttp.ClientSession, _ctx: Any, params: aiohttp.TraceRequestRedirectParams
) -> None:
    """aiohttp reports a redirect before following it: check the Location target."""
    location = params.response.headers.get("Location")
    if location:
        _check_literal_host(params.url.join(yarl.URL(location)))


class PoliteHttpClient:
    def __init__(
        self,
        timeout: int,
        requests_per_second: float,
        max_concurrency: int,
        retries: int = 2,
        gate: Callable[[], Awaitable[None]] | None = None,
        allow_private: bool | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        # `gate` runs before every request: it waits while the scraper is
        # paused and raises ScraperStopped once it is stopped.
        from backend.core.platform.config import settings

        self._gate = gate
        # Extra headers of every request (e.g. a Hub token). aiohttp drops Authorization on a redirect to another
        # origin, so a token is not sent on to a CDN.
        self._headers = dict(headers or {})
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        # The operator's ceiling (Settings screen) wins over a faster rate asked for by a run; read per client, so a
        # change applies from the next run.
        self.requests_per_second = min(requests_per_second, settings.SCRAPER_MAX_REQUESTS_PER_SECOND)
        self._min_interval = 1.0 / self.requests_per_second
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._rate_lock = asyncio.Lock()
        self._next_slot = 0.0
        self._retries = retries
        self._session: aiohttp.ClientSession | None = None
        if allow_private is None:
            allow_private = settings.SCRAPER_ALLOW_PRIVATE_NETWORKS
        self._allow_private = allow_private

    async def __aenter__(self) -> PoliteHttpClient:
        connector: aiohttp.TCPConnector | None = None
        trace_configs: list[aiohttp.TraceConfig] = []
        if not self._allow_private:
            connector = aiohttp.TCPConnector(resolver=PublicOnlyResolver())
            trace = aiohttp.TraceConfig()
            trace.on_request_start.append(_refuse_private_literal)
            trace.on_request_redirect.append(_refuse_private_redirect)
            trace_configs.append(trace)
        self._session = aiohttp.ClientSession(
            timeout=self._timeout,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": BROWSER_ACCEPT,
                "Accept-Language": "en-US,en;q=0.7",
                **self._headers,
            },
            connector=connector,
            trace_configs=trace_configs,
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._session is not None:
            await self._session.close()

    @property
    def session(self) -> aiohttp.ClientSession:
        """The open session; the client only works inside ``async with``."""
        if self._session is None:
            raise RuntimeError("PoliteHttpClient used outside 'async with'")
        return self._session

    async def _wait_for_slot(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._min_interval
        if wait > 0:
            await asyncio.sleep(wait)

    async def download(
        self, url: str, dest: Path, on_progress: Callable[[int, int | None], Any], timeout: float = 600
    ) -> None:
        """Stream a large file to disk, reporting (bytes_done, total_bytes)."""
        tmp = dest.with_suffix(dest.suffix + ".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self._gate is not None:
            await self._gate()
        async with self._semaphore:
            await self._wait_for_slot()
            async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=timeout, sock_read=60)) as resp:
                if resp.status != HTTPStatus.OK:
                    raise HttpError(url, resp.status)
                total = resp.content_length
                done = 0
                last_report = 0.0
                with tmp.open("wb") as f:
                    async for chunk in resp.content.iter_chunked(256 * 1024):
                        f.write(chunk)
                        done += len(chunk)
                        if time.monotonic() - last_report > 1.0:
                            last_report = time.monotonic()
                            await on_progress(done, total)
        tmp.replace(dest)

    async def request(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        as_json: bool = False,
        max_bytes: int | None = None,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> tuple[Any, str]:
        """GET a URL. Returns (body, final_url); body is text or parsed JSON."""
        last_exc: Exception | None = None
        retries = self._retries if retries is None else retries
        req_timeout = aiohttp.ClientTimeout(total=timeout) if timeout else None
        for attempt in range(retries + 1):
            if self._gate is not None:
                await self._gate()
            async with self._semaphore:
                await self._wait_for_slot()
                try:
                    async with self.session.get(url, params=params, allow_redirects=True, timeout=req_timeout) as resp:
                        if resp.status in (429, 500, 502, 503, 504) and attempt < retries:
                            retry_after = resp.headers.get("Retry-After", "")
                            delay = float(retry_after) if retry_after.isdigit() else 2.0 * (attempt + 1)
                            last_exc = HttpError(url, resp.status)
                            await asyncio.sleep(min(delay, 30))
                            continue
                        if resp.status != HTTPStatus.OK:
                            raise HttpError(url, resp.status)
                        if as_json:
                            return await resp.json(content_type=None), str(resp.url)
                        if max_bytes:
                            raw = await resp.content.read(max_bytes)
                            text = raw.decode(resp.charset or "utf-8", errors="replace")
                        else:
                            text = await resp.text(errors="replace")
                        return text, str(resp.url)
                except BlockedAddressError:
                    raise  # not transient: do not retry
                except (TimeoutError, aiohttp.ClientError) as exc:
                    last_exc = exc
                    if attempt < retries:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    raise
        raise last_exc or RuntimeError(f"Request failed: {url}")


# ---------------------------------------------------------------------------
# Shared run context and scraper base class
# ---------------------------------------------------------------------------


class CollectionContext:
    """State shared by all scrapers of one job: limits, dedup, documents."""

    def __init__(self, topic: str, limit: int, tracker: CollectionTracker, settings: dict[str, Any]) -> None:
        self.topic = topic
        self.limit = limit
        self.tracker = tracker
        self.settings = settings
        self.documents: list[Document] = []
        self._seen_ids: set[str] = set()
        self._seen_content: set[str] = set()
        self._lock = asyncio.Lock()
        self.limit_reached = asyncio.Event()
        self.scrapers: list[SourceScraper] = []
        self._capacity_changed = asyncio.Condition()
        # Returns "paused", "stopped" or None for a scraper id (user controls).
        self.control: Callable[[str], str | None] = lambda scraper_id: None

    def effective_quota(self, scraper: SourceScraper) -> int:
        """
        A scraper's share of the limit, plus an equal part of what finished
        scrapers left unused (e.g. a source that failed or ran out of results).
        """
        spare = sum(max(0, s.quota - s.collected) for s in self.scrapers if s.finished)
        active = [s for s in self.scrapers if not s.finished]
        extra = -(-spare // len(active)) if active else 0  # ceil division
        return min(self.limit, scraper.quota + extra)

    async def notify_capacity_changed(self) -> None:
        async with self._capacity_changed:
            self._capacity_changed.notify_all()

    async def wait_capacity_changed(self, timeout: float = 5.0) -> None:
        async with self._capacity_changed:
            try:
                await asyncio.wait_for(self._capacity_changed.wait(), timeout)
            except TimeoutError:
                pass

    async def accept(self, doc: Document) -> tuple[bool, str]:
        """Add a document unless it is a duplicate or the overall limit is reached."""
        fingerprint = hashlib.sha1(re.sub(r"\s+", " ", doc.content[:5000]).strip().lower().encode()).hexdigest()
        async with self._lock:
            if self.limit_reached.is_set():
                return False, "overall limit reached"
            if doc.id in self._seen_ids or fingerprint in self._seen_content:
                return False, "duplicate"
            self._seen_ids.add(doc.id)
            self._seen_content.add(fingerprint)
            self.documents.append(doc)
            if len(self.documents) >= self.limit:
                self.limit_reached.set()
            return True, ""


class SourceScraper(ABC):
    id: str = ""
    name: str = ""
    kind: str = ""
    min_chars: int = 300

    def __init__(self, ctx: CollectionContext, quota: int) -> None:
        self.ctx = ctx
        self.quota = quota
        self.collected = 0
        s = ctx.settings
        self.http = PoliteHttpClient(
            timeout=s.get("timeout", 15),
            requests_per_second=s.get("requests_per_second", 2.0),
            max_concurrency=s.get("max_concurrency", 3),
            gate=self.checkpoint,
        )
        self._paused_from: tuple[str, str] | None = None
        self.stopped_by_user = False
        self.max_chars = int(s.get("max_chars_per_document", 100_000))
        self.concurrency = int(s.get("max_concurrency", 3))
        self.finished = False
        self.status = ctx.tracker.add_scraper(self.id, self.name, self.kind, quota)
        ctx.scrapers.append(self)

    # --- reporting helpers -------------------------------------------------

    async def report(self, event: str | None = None, level: str = "info", **changes: Any) -> None:
        await self.ctx.tracker.update(self.id, event=event, level=level, **changes)

    async def checkpoint(self) -> None:
        """
        Honour user controls: wait here while paused, raise ScraperStopped once
        stopped. Called before every request and before each item.
        """
        state = self.ctx.control(self.id)
        if state is None:
            return
        if state == "stopped":
            raise ScraperStopped()
        if self._paused_from is None:  # first worker to notice reports it
            self._paused_from = (self.status.state, self.status.activity)
            await self.report("Paused", state=PAUSED, activity="Paused by user", force=True)
        while True:
            await asyncio.sleep(0.5)
            state = self.ctx.control(self.id)
            if state == "stopped":
                raise ScraperStopped()
            if state is None:
                break
        if self._paused_from is not None:
            prev_state, prev_activity = self._paused_from
            self._paused_from = None
            await self.report("Resumed", state=prev_state, activity=prev_activity, force=True)

    def should_stop(self) -> bool:
        return self.ctx.limit_reached.is_set() or self.collected >= self.ctx.effective_quota(self)

    async def has_capacity(self) -> bool:
        """
        True while this scraper may collect more. At its quota it waits (instead
        of quitting) while other sources are still running, in case they fall
        short and leave spare quota.
        """
        waiting = False
        while True:
            await self.checkpoint()
            if self.ctx.limit_reached.is_set():
                return False
            quota = self.ctx.effective_quota(self)
            if self.collected < quota:
                if waiting:
                    await self.report(
                        f"Spare quota available: continuing up to {quota} documents", state=FETCHING, quota=quota
                    )
                return True
            others_running = any(not s.finished for s in self.ctx.scrapers if s is not self)
            if not others_running:
                return False
            if not waiting:
                waiting = True
                await self.report(
                    state=WAITING, activity="Quota reached; waiting in case other sources fall short", current_url=None
                )
            await self.ctx.wait_capacity_changed()

    async def add_document(self, content: str, metadata: dict[str, Any], doc_key: str) -> bool:
        """Quality-check, dedupe and store one document; updates live counters."""
        content = (content or "").strip()
        truncated = len(content) > self.max_chars
        if truncated:
            content = content[: self.max_chars]
        if len(content) < self.min_chars:
            await self.report(inc_rejected=1)
            return False
        if self.should_stop():
            return False  # quota filled by parallel fetches meanwhile
        doc = Document(
            id=hashlib.md5(f"{self.id}:{doc_key}".encode()).hexdigest(),
            content=content,
            metadata={
                **metadata,
                "topic": self.ctx.topic,
                "scraper": self.id,
                "kind": self.kind,
                "truncated": truncated,
                "characters": len(content),
            },
            source=self.id,
            timestamp=datetime.now(UTC),
        )
        accepted, _reason = await self.ctx.accept(doc)
        if not accepted:
            await self.report(inc_rejected=1)
            return False
        self.collected += 1
        await self.report(inc_collected=1, inc_characters=len(content), quota=self.ctx.effective_quota(self))
        return True

    # --- lifecycle -----------------------------------------------------------

    async def run(self) -> None:
        await self.report(f"Started ({self.kind})", state=SEARCHING, activity="Starting", force=True)
        try:
            async with self.http:
                await self.collect()
            await self._finish_done()
        except ScraperStopped:
            self.finished = True
            self.stopped_by_user = True
            await self.report(
                f"Stopped by user with {self.collected} documents",
                level="warning",
                state=STOPPED,
                activity=f"Stopped by user ({self.collected} documents kept)",
            )
        except asyncio.CancelledError:
            if self.ctx.limit_reached.is_set():
                await self._finish_done()  # stopped by the collector: limit reached
                return
            self.finished = True
            await self.report("Cancelled", level="warning", state=CANCELLED, activity="Cancelled")
            raise
        except Exception as exc:
            logger.warning("%s scraper failed: %s", self.id, describe_error(exc), exc_info=True)
            self.finished = True
            msg = describe_error(exc)
            await self.report(
                f"Failed: {msg}", level="error", state=FAILED, activity=f"Failed: {msg}", last_error=msg, inc_errors=1
            )
        finally:
            self.finished = True
            await self.ctx.notify_capacity_changed()

    async def _finish_done(self) -> None:
        self.finished = True
        if self.ctx.limit_reached.is_set():
            note = "Stopped: overall document limit reached"
        elif self.collected >= self.ctx.effective_quota(self):
            note = f"Collected its share ({self.collected} documents)"
        else:
            note = "No more results for this topic"
        await self.report(f"Finished with {self.collected} documents. {note}", state=DONE, activity=note)

    async def fetch_each(self, items: list[Any], worker: Callable[[Any], Any]) -> None:
        """
        Process items with a small worker pool. Each worker checks this
        scraper's share before taking the next item, so at most
        `max_concurrency` items are in flight and a scraper whose share is
        full waits for spare quota instead of over-fetching.
        """
        queue: asyncio.Queue[Any] = asyncio.Queue()
        for item in items:
            queue.put_nowait(item)

        async def run_worker() -> None:
            while not queue.empty():
                if not await self.has_capacity():
                    return
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await worker(item)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # one bad item must not end the scraper: report it and go on
                    msg = describe_error(exc)
                    logger.debug("%s scraper: item failed: %s", self.id, msg, exc_info=True)
                    await self.report(f"Error: {msg}", level="warning", inc_errors=1, last_error=msg)

        workers = [asyncio.create_task(run_worker()) for _ in range(max(1, min(self.concurrency, len(items))))]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                task.cancel()

    @abstractmethod
    async def collect(self) -> None: ...


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------


class WikipediaScraper(SourceScraper):
    id, name, kind = "wikipedia", "Wikipedia", "encyclopedia"
    min_chars = 500
    API = "https://en.wikipedia.org/w/api.php"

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


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------


class ArxivScraper(SourceScraper):
    id, name, kind = "arxiv", "arXiv", "academic"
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


# ---------------------------------------------------------------------------
# General web (search + crawl)
# ---------------------------------------------------------------------------


def topic_stems(topic: str) -> list[str]:
    """
    Rough word stems for relevance checks, so "volcanoes" also matches
    "volcano" and "volcanic", and "studies" matches "study".
    """
    stems = []
    for word in re.findall(r"[a-z0-9]+", topic.lower()):
        if len(word) <= _MAX_IGNORED_WORD_LEN:
            continue
        for suffix, repl in (("ies", "y"), ("oes", "o"), ("es", ""), ("s", "")):
            if len(word) > _MIN_STEM_LEN and word.endswith(suffix) and not word.endswith("ss"):
                word = word[: -len(suffix)] + repl
                break
        stems.append(word[: max(_MIN_STEM_LEN, len(word) - 1)] if len(word) > _TRIM_WORD_LEN else word)
    return stems or [topic.lower()]


def _allowed_url(url: str) -> bool:
    if not url or not url.startswith("http"):
        return False
    lowered = url.lower()
    host = urlparse(lowered).netloc
    if any(d in host or d in lowered for d in EXCLUDED_DOMAINS):
        return False
    return not urlparse(lowered).path.endswith(EXCLUDED_EXTENSIONS)


def extract_main_text(html: str) -> tuple[str, str, BeautifulSoup]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    blocks = [
        el.get_text(" ", strip=True) for el in root.find_all(["p", "li", "h1", "h2", "h3", "h4", "blockquote", "pre"])
    ]
    text = "\n".join(b for b in blocks if len(b) > _MIN_BLOCK_CHARS)
    if len(text) < _MIN_MAIN_TEXT_CHARS:
        text = root.get_text("\n", strip=True)
    return text, title, soup


class WebScraper(SourceScraper):
    """Crawls the web sources Wikipedia cites on the topic, then related links (max_depth)."""

    id, name, kind = "web", "Web crawler", "web"
    min_chars = 800

    def __init__(self, ctx: CollectionContext, quota: int) -> None:
        super().__init__(ctx, quota)
        self.max_depth = int(ctx.settings.get("max_depth", 1))
        self._robots: dict[str, robotparser.RobotFileParser | None] = {}
        self._visited: set[str] = set()
        self._keywords = topic_stems(ctx.topic)

    async def _can_fetch(self, url: str) -> bool:
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            parser = robotparser.RobotFileParser()
            try:
                text, _ = await self.http.request(f"{base}/robots.txt", max_bytes=200_000, timeout=6, retries=0)
                parser.parse(text.splitlines())
                self._robots[base] = parser
            except Exception:
                logger.debug("No readable robots.txt at %s", base, exc_info=True)
                self._robots[base] = None  # no readable robots.txt: allowed
        robots = self._robots[base]
        return robots is None or robots.can_fetch(USER_AGENT, url)

    async def _search(self) -> list[str]:
        """
        Seed URLs: the external sources cited by the top Wikipedia articles on
        the topic. (General search engines return junk to automated clients.)
        Links are interleaved across domains so no single site dominates.
        """
        await self.report(activity=f'Finding sources cited by Wikipedia articles on "{self.ctx.topic}"')
        data, _ = await self.http.request(
            WikipediaScraper.API,
            as_json=True,
            params={
                "action": "query",
                "list": "search",
                "srsearch": self.ctx.topic,
                "srlimit": 5,
                "format": "json",
            },
        )
        titles = [hit["title"] for hit in data.get("query", {}).get("search", [])]
        by_domain: dict[str, list[str]] = {}
        for title in titles:
            await self.report(activity=f"Reading the references of: {title}")
            page, _ = await self.http.request(
                WikipediaScraper.API,
                as_json=True,
                params={
                    "action": "query",
                    "prop": "extlinks",
                    "titles": title,
                    "ellimit": 500,
                    "format": "json",
                },
            )
            for p in page.get("query", {}).get("pages", {}).values():
                for link in p.get("extlinks", []):
                    url = link.get("*", "")
                    url = "https:" + url if url.startswith("//") else url
                    host = urlparse(url).netloc.lower()
                    if _allowed_url(url) and not any(h in host for h in SEED_EXCLUDED_HOSTS):
                        bucket = by_domain.setdefault(host, [])
                        if url not in bucket:
                            bucket.append(url)
        # Round-robin across domains; archived copies last.
        domains = sorted(by_domain, key=lambda h: ("archive.org" in h, -len(by_domain[h])))
        urls: list[str] = []
        while any(by_domain[h] for h in domains):
            for h in domains:
                if by_domain[h]:
                    urls.append(by_domain[h].pop(0))
        return urls[: max(20, self.quota * 4)]

    def _related_links(self, soup: BeautifulSoup, page_url: str, limit: int = 5) -> list[str]:
        host = urlparse(page_url).netloc
        found: list[str] = []
        for a in soup.find_all("a", href=True):
            url = urljoin(page_url, str(a["href"])).split("#")[0]
            if urlparse(url).netloc != host or not _allowed_url(url) or url in self._visited:
                continue
            label = (a.get_text(" ", strip=True) + " " + url).lower()
            if any(k in label for k in self._keywords) and url not in found:
                found.append(url)
            if len(found) >= limit:
                break
        return found

    async def collect(self) -> None:
        frontier = await self._search()
        await self.report(f"Found {len(frontier)} cited web sources", found=len(frontier), state=FETCHING)
        for depth in range(1, self.max_depth + 1):
            if not frontier or self.should_stop():
                break
            if depth > 1:
                await self.report(f"Crawling {len(frontier)} linked pages (depth {depth})", inc_found=len(frontier))
            next_frontier: list[str] = []

            async def fetch(url: str, depth: int = depth, next_frontier: list[str] = next_frontier) -> None:
                if url in self._visited:
                    return
                self._visited.add(url)
                if not await self._can_fetch(url):
                    await self.report(f"Skipped (robots.txt): {url}", inc_rejected=1)
                    return
                await self.report(activity=f"Fetching page (depth {depth}): {urlparse(url).netloc}", current_url=url)
                html, final_url = await self.http.request(url, max_bytes=3_000_000, retries=1)
                await self.report(inc_attempted=1)
                text, title, soup = extract_main_text(html)
                lowered = text.lower()
                if not all(k in lowered for k in self._keywords):
                    await self.report(
                        f"Skipped (page text never mentions the topic; may need JavaScript): {urlparse(final_url).netloc}",
                        inc_rejected=1,
                    )
                else:
                    await self.add_document(text, {"title": title, "url": final_url, "depth": depth}, final_url)
                if depth < self.max_depth:
                    next_frontier.extend(self._related_links(soup, final_url))

            await self.fetch_each(frontier, fetch)
            frontier = list(dict.fromkeys(u for u in next_frontier if u not in self._visited))


# ---------------------------------------------------------------------------
# Project Gutenberg (books)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Open Library (book descriptions)
# ---------------------------------------------------------------------------


class OpenLibraryScraper(SourceScraper):
    id, name, kind = "openlibrary", "Open Library", "book"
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


# ---------------------------------------------------------------------------
# Hugging Face Hub (dataset viewer API: no download of whole datasets)
# ---------------------------------------------------------------------------


HF_ROWS_PAGE = 100  # the viewer API's maximum page size


class HuggingFaceScraper(SourceScraper):
    """Rows of a Hub dataset as documents, read page by page through the dataset viewer API.

    Settings: ``hf_dataset`` (empty = the most downloaded dataset matching the topic), ``hf_config`` (empty = the
    first), ``hf_split`` (default train) and ``hf_text_field`` (empty = the string column with the longest text).
    Only datasets the viewer supports (public, Parquet-converted) can be imported.
    """

    id, name, kind = "huggingface", "Hugging Face Hub", "dataset"
    min_chars = 50
    HUB = "https://huggingface.co/api/datasets"
    VIEWER = "https://datasets-server.huggingface.co"

    async def _find_dataset(self) -> str:
        wanted = str(self.ctx.settings.get("hf_dataset") or "").strip()
        if wanted:
            return wanted
        await self.report(activity=f'Searching the Hub for datasets about "{self.ctx.topic}"')
        hits, _ = await self.http.request(
            self.HUB, as_json=True, params={"search": self.ctx.topic, "sort": "downloads", "limit": 10}
        )
        for hit in hits or []:
            dataset = str(hit.get("id", ""))
            if dataset and not hit.get("gated") and not hit.get("private"):
                return dataset
        raise ValueError(f'No public Hugging Face dataset matches "{self.ctx.topic}"; set hf_dataset')

    async def _config_and_split(self, dataset: str) -> tuple[str, str]:
        data, _ = await self.http.request(f"{self.VIEWER}/splits", as_json=True, params={"dataset": dataset})
        splits = [(s["config"], s["split"]) for s in data.get("splits", [])]
        if not splits:
            raise ValueError(f"{dataset}: {data.get('error') or 'the dataset viewer has no splits for it'}")
        config = str(self.ctx.settings.get("hf_config") or "") or splits[0][0]
        split = str(self.ctx.settings.get("hf_split") or "train")
        if (config, split) not in splits:
            available = ", ".join(f"{c}/{s}" for c, s in splits[:12])
            raise ValueError(f"{dataset} has no {config}/{split}; available: {available}")
        return config, split

    def _text_column(self, rows: list[dict[str, Any]]) -> str:
        wanted = str(self.ctx.settings.get("hf_text_field") or "")
        if wanted:
            return wanted
        lengths: dict[str, int] = {}
        for row in rows:
            for key, value in row.items():
                if isinstance(value, str):
                    lengths[key] = lengths.get(key, 0) + len(value)
        if not lengths:
            raise ValueError("The dataset has no text columns; set hf_text_field")
        return max(lengths, key=lambda k: lengths[k])

    async def collect(self) -> None:
        dataset = await self._find_dataset()
        config, split = await self._config_and_split(dataset)
        await self.report(f"Importing {dataset} ({config}/{split})", state=FETCHING)
        column = ""
        offset = 0
        while await self.has_capacity():
            await self.checkpoint()
            page, _ = await self.http.request(
                f"{self.VIEWER}/rows",
                as_json=True,
                params={"dataset": dataset, "config": config, "split": split, "offset": offset, "length": HF_ROWS_PAGE},
            )
            rows = [r.get("row", {}) for r in page.get("rows", [])]
            if not rows:
                break
            column = column or self._text_column(rows)
            if column not in rows[0]:
                raise ValueError(f"{dataset} has no column {column!r}; columns: {', '.join(rows[0])}")
            await self.report(activity=f"Rows {offset}-{offset + len(rows)} of {dataset}", inc_attempted=len(rows))
            url = f"https://huggingface.co/datasets/{dataset}"
            for i, row in enumerate(rows):
                text = row.get(column)
                if not isinstance(text, str):
                    continue
                meta = {"title": f"{dataset} #{offset + i}", "url": url, "dataset": dataset, "config": config,
                        "split": split, "row": offset + i}
                await self.add_document(text, meta, f"hf:{dataset}/{config}/{split}/{offset + i}")
                if not await self.has_capacity():
                    return
            offset += len(rows)
            if offset >= int(page.get("num_rows_total") or 0):
                break


SCRAPER_CLASSES = {
    cls.id: cls
    for cls in (WikipediaScraper, ArxivScraper, WebScraper, GutenbergScraper, OpenLibraryScraper, HuggingFaceScraper)
}
