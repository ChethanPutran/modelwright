"""Collects images with captions (D24 §4) from Wikimedia Commons or from the pages a run lists."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib import robotparser
from urllib.parse import urlparse

import aiohttp
from bs4 import BeautifulSoup

from backend.core.engines.data_collection.base import Document
from backend.core.engines.data_collection.progress import FETCHING, SEARCHING
from backend.core.engines.data_collection.sources import (
    USER_AGENT,
    CollectionContext,
    HttpError,
    ResponseTooLarge,
    SourceScraper,
    describe_error,
)
from modelwright_scrapers.images import (
    MAX_PAGE_BYTES,
    UNLICENSED,
    CommonsApiError,
    ImageRejected,
    NearDuplicates,
    check_commons_answer,
    check_image,
    commons_images,
    get_filter,
    opted_out,
    page_images,
    page_license,
    write_manifest,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageCandidate:
    url: str
    caption: str
    license: str
    page: str
    author: str = ""
    title: str = ""
    check_robots: bool = False  # general web pages: robots.txt decides; Commons is read through its API


class ImageScraper(SourceScraper):
    """
    Collects (image, caption) pairs into ``<image_dir>/images`` for an ``image_text`` dataset. Without
    ``image_pages`` it searches Wikimedia Commons, whose API states each file's licence; with it, it reads those
    pages (``<img>`` with a ``<figcaption>`` or ``alt`` text). Pages are fetched only where ``robots.txt`` allows and
    skipped when they or their images say ``noai`` / ``noimageai``. Items with no stated licence are dropped unless the
    run sets ``allow_unlicensed``. Every image must be a decodable jpeg, png or webp within the byte and dimension
    limits, pass the configured ``ImageFilter`` (a filter that cannot load stops the run), and not repeat an earlier
    one by content hash or perceptual hash.
    """

    id, name, kind = "images", "Image-caption pairs", "images"
    description = "Images with captions from Wikimedia Commons, or from the pages you list"
    min_chars = 8
    writes_dataset = True
    COMMONS_API = "https://commons.wikimedia.org/w/api.php"
    MAX_CANDIDATES = 500
    COMMONS_BUSY_RETRIES = 3
    COMMONS_BUSY_WAIT_SECONDS = 10.0  # the search backend says "too busy" in bursts; waiting a little clears it

    def __init__(self, ctx: CollectionContext, quota: int) -> None:
        super().__init__(ctx, quota)
        s = ctx.settings
        if not s.get("image_dir"):
            raise ValueError("The image scraper needs an output folder (image_dir)")
        self.images_dir = Path(str(s["image_dir"])) / "images"
        self.pages = [str(u) for u in s.get("image_pages") or []]
        self.allow_unlicensed = bool(s.get("allow_unlicensed", False))
        self.min_side = int(s.get("min_image_side", 128))
        self.max_side = int(s.get("max_image_side", 8000))
        self.max_bytes = int(s.get("max_image_bytes", 5_000_000))
        self.filter = get_filter(str(s.get("image_filter", "default")))  # raises when it cannot be used
        self._near = NearDuplicates(int(s.get("near_duplicate_distance", 3)))
        self._robots: dict[str, robotparser.RobotFileParser | None] = {}
        self._warned_unlicensed = False

    @classmethod
    def finish_dataset(cls, documents: list[Document], folder: Path) -> None:
        """An image run's output is an ``image_text`` dataset folder: ``images/`` and ``manifest.jsonl``."""
        write_manifest(documents, folder)

    async def _robots_allow(self, url: str) -> bool:
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            parser = robotparser.RobotFileParser()
            try:
                text, _ = await self.http.request(f"{base}/robots.txt", max_bytes=200_000, timeout=6, retries=0)
                parser.parse(text.splitlines())
                self._robots[base] = parser
            except (HttpError, aiohttp.ClientError, TimeoutError):
                logger.debug("No readable robots.txt at %s", base, exc_info=True)
                self._robots[base] = None  # no readable robots.txt: allowed
        robots = self._robots[base]
        return robots is None or robots.can_fetch(USER_AGENT, url)

    async def _skip(self, what: str, reason: str) -> None:
        await self.report(f"Skipped {what}: {reason}", inc_rejected=1)

    async def _page_candidates(self, page_url: str) -> list[ImageCandidate]:
        if not await self._robots_allow(page_url):
            await self._skip(page_url, "robots.txt disallows it")
            return []
        response, final_url = await self.http.request(page_url, as_bytes=True, max_bytes=MAX_PAGE_BYTES)
        html = BeautifulSoup(response.body.decode("utf-8", errors="replace"), "html.parser")
        if opted_out(response.headers.get("x-robots-tag"), html):
            await self._skip(page_url, "the page opts out of AI use (noai)")
            return []
        license_id = page_license(html)
        return [
            ImageCandidate(img.url, img.caption, license_id, final_url, check_robots=True)
            for img in page_images(html, final_url)
        ]

    async def _commons_answer(self, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.COMMONS_BUSY_RETRIES + 1):
            await self.checkpoint()
            data, _ = await self.http.request(self.COMMONS_API, as_json=True, params=params)
            try:
                check_commons_answer(data)
                return cast("dict[str, Any]", data)
            except CommonsApiError as exc:
                if "busy" not in exc.code or attempt == self.COMMONS_BUSY_RETRIES:
                    raise
                await self.report(f"{exc}; retrying", level="warning")
                await asyncio.sleep(self.COMMONS_BUSY_WAIT_SECONDS * (attempt + 1))
        raise AssertionError("unreachable")  # pragma: no cover

    async def _commons_candidates(self) -> list[ImageCandidate]:
        want = min(self.MAX_CANDIDATES, max(20, self.quota * 3))
        params: dict[str, Any] = {
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"{self.ctx.topic} filetype:bitmap",
            "gsrlimit": min(50, want),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1024,
            "format": "json",
        }
        found: list[ImageCandidate] = []
        while len(found) < want:
            data = await self._commons_answer(params)
            found += [
                ImageCandidate(c.url, c.caption, c.license, c.page, c.author, c.title)
                for c in commons_images(data)
            ]
            more = data.get("continue")
            if not more:
                break
            params = {**params, **more}
        return found[:want]

    async def collect(self) -> None:
        if self.pages:
            await self.report(activity=f"Reading {len(self.pages)} listed pages", state=SEARCHING)
            candidates: list[ImageCandidate] = []
            for page in self.pages:
                await self.checkpoint()
                try:
                    candidates += await self._page_candidates(page)
                except (HttpError, ResponseTooLarge, aiohttp.ClientError, TimeoutError) as exc:
                    await self.report(f"Could not read {page}: {describe_error(exc)}", level="warning", inc_errors=1)
        else:
            await self.report(activity=f'Searching Wikimedia Commons for "{self.ctx.topic}"', state=SEARCHING)
            candidates = await self._commons_candidates()
        await self.report(f"Found {len(candidates)} images", found=len(candidates), state=FETCHING)
        await self.fetch_each(candidates, self._fetch_image)

    async def _fetch_image(self, item: ImageCandidate) -> None:
        await self.report(activity=f"Downloading image: {item.title or item.caption[:60]}", current_url=item.url)
        await self.report(inc_attempted=1)
        if item.license == UNLICENSED:
            if not self.allow_unlicensed:
                await self._skip(item.url, "no licence is stated (allow_unlicensed is off)")
                return
            if not self._warned_unlicensed:
                self._warned_unlicensed = True
                await self.report(
                    "Keeping images with no stated licence (allow_unlicensed): you are responsible for the rights",
                    level="warning",
                )
        if item.check_robots and not await self._robots_allow(item.url):
            await self._skip(item.url, "robots.txt disallows it")
            return
        try:
            response, _ = await self.http.request(item.url, as_bytes=True, max_bytes=self.max_bytes)
        except ResponseTooLarge as exc:
            await self._skip(item.url, str(exc))
            return
        if opted_out(response.headers.get("x-robots-tag")):
            await self._skip(item.url, "the image opts out of AI use (noai)")
            return
        try:
            image = await asyncio.to_thread(
                check_image,
                response.body,
                response.content_type,
                min_side=self.min_side,
                max_side=self.max_side,
                filter_=self.filter,
            )
        except ImageRejected as exc:
            await self._skip(item.url, str(exc))
            return
        digest = hashlib.sha256(image.data).hexdigest()
        if self._near.add(image.dhash):
            await self._skip(item.url, "it repeats an earlier image")
            return
        if self.should_stop():
            return
        file_name = f"{digest[:32]}{image.suffix}"
        doc = Document(
            id=hashlib.md5(f"{self.id}:{digest}".encode()).hexdigest(),
            content=item.caption,
            metadata={
                "title": item.title or item.caption[:80],
                "url": item.page or item.url,
                "image": f"images/{file_name}",
                "image_url": item.url,
                "license": item.license,
                "author": item.author,
                "width": image.width,
                "height": image.height,
                "topic": self.ctx.topic,
                "scraper": self.id,
                "kind": self.kind,
            },
            source=self.id,
            timestamp=datetime.now(UTC),
        )
        accepted, _reason = await self.ctx.accept(doc, fingerprint=digest)
        if not accepted:
            await self.report(inc_rejected=1)
            return
        self.images_dir.mkdir(parents=True, exist_ok=True)
        (self.images_dir / file_name).write_bytes(image.data)
        self.collected += 1
        await self.report(inc_collected=1, inc_characters=len(item.caption), quota=self.ctx.effective_quota(self))
