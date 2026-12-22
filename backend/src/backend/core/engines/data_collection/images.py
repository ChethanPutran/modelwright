"""Helpers of the image scraper (D24 §4): reading pages, licences and opt-outs, validating and fingerprinting images,
and the pluggable safety filter. Pure functions and small classes, so they are tested without a network; the scraper
itself (``ImageScraper``) is in ``sources.py`` beside the other scrapers.
"""

from __future__ import annotations

import io
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

ALLOWED_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
FORMAT_SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
MAX_PIXELS = 25_000_000  # refused before decoding (decompression bombs)
MAX_PAGE_BYTES = 2_000_000
MIN_CAPTION_CHARS = 8
MAX_CAPTION_CHARS = 1000
OPT_OUT_TOKENS = ("noai", "noimageai")
HASH_SIZE = 8  # dHash: HASH_SIZE x HASH_SIZE bits
UNLICENSED = "unknown"


class ImageRejected(ValueError):
    """An image that is not kept; the message is the reason shown in the run log."""


# --- opt-outs ------------------------------------------------------------------------------------------------------


def opted_out(header_value: str | None, html: BeautifulSoup | None = None) -> bool:
    """True when an ``X-Robots-Tag`` header or a ``<meta name="robots">`` tag of the page says ``noai`` or
    ``noimageai`` (the opt-outs of AI training that sites use)."""
    values = [header_value or ""]
    if html is not None:
        for tag in html.find_all("meta"):
            if str(tag.get("name", "")).lower() in {"robots", "googlebot", "*"}:
                values.append(str(tag.get("content", "")))
    text = " ".join(values).lower()
    return any(token in text for token in OPT_OUT_TOKENS)


# --- pages ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PageImage:
    url: str
    caption: str


def clean_text(text: str, limit: int = MAX_CAPTION_CHARS) -> str:
    return " ".join(text.split())[:limit]


def html_to_text(fragment: str) -> str:
    return clean_text(BeautifulSoup(fragment or "", "html.parser").get_text(" "))


def page_license(html: BeautifulSoup) -> str:
    """The licence a page states: a ``rel="license"`` link, or a licence/rights meta tag; ``unknown`` otherwise."""
    for tag in html.find_all(["a", "link"], href=True):
        rel: Any = tag.get("rel") or []
        if "license" in [str(r).lower() for r in rel]:
            return str(tag["href"])
    for tag in html.find_all("meta"):
        if str(tag.get("name", "")).lower() in {"license", "dc.rights", "dcterms.rights", "copyright"}:
            content = clean_text(str(tag.get("content", "")), 200)
            if content:
                return content
    return UNLICENSED


def page_images(html: BeautifulSoup, base_url: str) -> list[PageImage]:
    """The ``<img>`` elements of a page with a caption: the ``<figcaption>`` of its ``<figure>``, else the ``alt``
    text. Pictures without a usable caption, data URIs and non-http sources are left out."""
    found: list[PageImage] = []
    seen: set[str] = set()
    for img in html.find_all("img"):
        src = str(img.get("src") or "")
        url = urljoin(base_url, src)
        if not src or urlparse(url).scheme not in {"http", "https"} or url in seen:
            continue
        figure = img.find_parent("figure")
        caption_tag = figure.find("figcaption") if figure is not None else None
        caption = clean_text(caption_tag.get_text(" ")) if caption_tag is not None else ""
        caption = caption or clean_text(str(img.get("alt") or ""))
        if len(caption) < MIN_CAPTION_CHARS:
            continue
        seen.add(url)
        found.append(PageImage(url=url, caption=caption))
    return found


# --- images --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedImage:
    data: bytes
    format: str
    width: int
    height: int
    dhash: int

    @property
    def suffix(self) -> str:
        return FORMAT_SUFFIX[self.format]


def check_image(
    data: bytes, content_type: str | None, *, min_side: int, max_side: int, filter_: ImageFilter
) -> CheckedImage:
    """Validate downloaded bytes: allowed type, decodes, dimensions within bounds, passes the filter. Raises
    ``ImageRejected`` with the reason otherwise."""
    from PIL import Image, UnidentifiedImageError

    declared = (content_type or "").split(";")[0].strip().lower()
    if declared not in ALLOWED_TYPES:
        raise ImageRejected(f"content type {declared or 'missing'} is not jpeg, png or webp")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = str(probe.format)
            width, height = probe.size
            if fmt not in FORMAT_SUFFIX or fmt != ALLOWED_TYPES[declared]:
                raise ImageRejected(f"the file is {fmt}, not the declared {declared}")
            if width * height > MAX_PIXELS:
                raise ImageRejected(f"{width}x{height} is over {MAX_PIXELS // 10**6} million pixels")
            if min(width, height) < min_side:
                raise ImageRejected(f"{width}x{height} is smaller than {min_side} pixels on a side")
            if max(width, height) > max_side:
                raise ImageRejected(f"{width}x{height} is larger than {max_side} pixels on a side")
            probe.load()
            reason = filter_.check(probe)
            if reason:
                raise ImageRejected(reason)
            return CheckedImage(data, fmt, width, height, dhash(probe))
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        if isinstance(exc, ImageRejected):
            raise
        raise ImageRejected(f"the image does not decode ({exc})") from exc


def dhash(image: Image.Image) -> int:
    """Difference hash: 64 bits that stay nearly equal when an image is resized or re-compressed."""
    from PIL import Image as PILImage

    small = image.convert("L").resize((HASH_SIZE + 1, HASH_SIZE), PILImage.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    for row in range(HASH_SIZE):
        for col in range(HASH_SIZE):
            bits = (bits << 1) | (pixels[row * (HASH_SIZE + 1) + col] > pixels[row * (HASH_SIZE + 1) + col + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class NearDuplicates:
    """Perceptual hashes seen so far; ``add`` says whether an image is a near-duplicate of an earlier one."""

    def __init__(self, max_distance: int) -> None:
        self.max_distance = max_distance
        self._hashes: list[int] = []

    def add(self, value: int) -> bool:
        if any(hamming(value, seen) <= self.max_distance for seen in self._hashes):
            return True
        self._hashes.append(value)
        return False


# --- the safety filter ---------------------------------------------------------------------------------------------


class ImageFilter(Protocol):
    def check(self, image: Image.Image) -> str | None:
        """A reason to reject the (decoded) image, or ``None`` to keep it."""
        ...


class DecodeFilter:
    """The default: decoding and size are checked by ``check_image``; this filter rejects nothing more."""

    def check(self, image: Image.Image) -> str | None:
        return None


class ClassifierFilter:
    """Rejects images an image-classification model labels with one of ``blocked`` at ``threshold`` or above. The
    model loads when the filter is built; a model that cannot load raises, so a run with a safety filter never
    silently continues without it."""

    def __init__(
        self,
        model_id: str,
        blocked: set[str],
        threshold: float,
        loader: Callable[[str], Callable[[Any], list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.blocked = {label.lower() for label in blocked}
        self.threshold = threshold
        try:
            self._classify = (loader or _load_classifier)(model_id)
        except Exception as exc:
            raise ImageFilterError(f"The image filter model {model_id!r} could not be loaded: {exc}") from exc

    def check(self, image: Image.Image) -> str | None:
        for prediction in self._classify(image.convert("RGB")):
            if str(prediction["label"]).lower() in self.blocked and float(prediction["score"]) >= self.threshold:
                return f"the safety filter flagged it as {prediction['label']}"
        return None


class ImageFilterError(RuntimeError):
    """The configured image filter does not exist or cannot be loaded."""


def _load_classifier(model_id: str) -> Callable[[Any], list[dict[str, Any]]]:
    from transformers import pipeline

    return cast("Callable[[Any], list[dict[str, Any]]]", pipeline("image-classification", model=model_id))


NSFW_MODEL = "Falconsai/nsfw_image_detection"
FILTERS: dict[str, Callable[[], ImageFilter]] = {
    "default": DecodeFilter,
    "nsfw": lambda: ClassifierFilter(NSFW_MODEL, {"nsfw"}, 0.5),
}


def get_filter(name: str) -> ImageFilter:
    """The filter registered as ``name``. An unknown name or a filter that fails to load raises
    ``ImageFilterError``: the run stops instead of collecting unchecked images."""
    factory = FILTERS.get(name or "default")
    if factory is None:
        raise ImageFilterError(f"Unknown image filter {name!r}. Available: {', '.join(FILTERS)}")
    return factory()


# --- Wikimedia Commons ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CommonsImage:
    url: str
    page: str
    caption: str
    license: str
    author: str
    title: str


class CommonsApiError(RuntimeError):
    """Commons answered with an API error (HTTP 200 and an ``error`` body); ``code`` tells a busy search from a bad request."""

    def __init__(self, code: str, info: str) -> None:
        super().__init__(f"Wikimedia Commons refused the search ({code}): {info}")
        self.code = code


def check_commons_answer(data: dict[str, Any]) -> None:
    """Raise ``CommonsApiError`` for an ``error`` answer. Commons reports a busy search this way with status 200, which
    the page loop would otherwise read as "no more results"."""
    error = data.get("error")
    if error:
        raise CommonsApiError(str(error.get("code", "unknown")), str(error.get("info", "")))


def commons_images(data: dict[str, Any]) -> list[CommonsImage]:
    """The images of one Commons API ``query`` answer (generator search with ``imageinfo`` and ``extmetadata``)."""
    out: list[CommonsImage] = []
    for page in (data.get("query") or {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        url = info.get("thumburl") or info.get("url")
        title = re.sub(r"\.\w+$", "", str(page.get("title", "")).removeprefix("File:")).replace("_", " ")
        caption = html_to_text((meta.get("ImageDescription") or {}).get("value", "")) or title
        license_name = clean_text((meta.get("LicenseShortName") or {}).get("value", ""), 100)
        if url:
            out.append(
                CommonsImage(
                    url=str(url),
                    page=str(info.get("descriptionurl") or ""),
                    caption=caption,
                    license=license_name or UNLICENSED,
                    author=html_to_text((meta.get("Artist") or {}).get("value", ""))[:200],
                    title=title,
                )
            )
    return out


# --- the dataset ---------------------------------------------------------------------------------------------------


def write_manifest(documents: list[Any], folder: Path, source: str = "images") -> int:
    """Write ``manifest.jsonl`` for the scraped pairs, so ``folder`` (with its ``images/``) is an ``image_text``
    dataset. Returns the number of rows."""
    rows = 0
    with (folder / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for doc in documents:
            meta = doc.metadata
            manifest.write(
                json.dumps(
                    {
                        "image": meta["image"],
                        "caption": doc.content,
                        "split": "train",
                        "source": meta.get("url") or source,
                        "license": meta.get("license"),
                        "width": meta.get("width"),
                        "height": meta.get("height"),
                        "author": meta.get("author") or None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            rows += 1
    return rows
