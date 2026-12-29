"""The image scraper (D24 §4): Commons and page sources, licences, opt-outs, limits, dedup, the safety filter and
stop. A fake HTTP layer replaces the network."""

import io
import json
from pathlib import Path

import pytest
from modelwright_scrapers import image_scraper
from modelwright_scrapers.image_scraper import ImageScraper
from modelwright_scrapers.images import (
    ClassifierFilter,
    ImageFilterError,
    commons_images,
    get_filter,
    write_manifest,
)
from PIL import Image

from backend.core.engines.data_collection import sources as sources_module
from backend.core.engines.data_collection.collector import MultiSourceCollector
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.engines.data_collection.sources import HttpError, RawResponse, ResponseTooLarge
from backend.core.engines.ml.modalities.image_text.data import accepts, read_pairs

SIZE = 160


def picture(kind: str, size: int = SIZE, fmt: str = "PNG") -> bytes:
    """A smooth test picture; each kind has a different perceptual hash."""
    img = Image.new("L", (size, size))
    for y in range(size):
        for x in range(size):
            if kind == "right":
                value = x * 255 // size
            elif kind == "left":
                value = 255 - x * 255 // size
            elif kind == "down":
                value = y * 255 // size
            else:  # blocks
                value = 255 if (x // (size // 4) + y // (size // 4)) % 2 else 0
            img.putpixel((x, y), value)
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format=fmt)
    return buffer.getvalue()


def raw(data: bytes, content_type: str = "image/png", **headers: str) -> RawResponse:
    return RawResponse(body=data, content_type=content_type, headers=headers)


class FakeWeb:
    """``responses`` maps a URL to a JSON object, text, a ``RawResponse`` or an exception to raise."""

    def __init__(self, responses: dict[str, object]) -> None:
        self.responses = responses
        self.requested: list[str] = []

    async def request(
        self, http, url, *, params=None, as_json=False, max_bytes=None, timeout=None, retries=None, as_bytes=False
    ):
        self.requested.append(url)
        item = self.responses.get(url)
        if item is None:
            raise HttpError(url, 404)
        if isinstance(item, Exception):
            raise item
        if as_bytes and max_bytes and isinstance(item, RawResponse) and len(item.body) > max_bytes:
            raise ResponseTooLarge(f"{url} is over the cap")
        if as_bytes and isinstance(item, str):
            return RawResponse(item.encode(), "text/html", {}), url
        return item, url


@pytest.fixture
def web(monkeypatch):
    def install(responses):
        fake = FakeWeb(responses)

        async def request(self, *args, **kwargs):
            return await fake.request(self, *args, **kwargs)

        monkeypatch.setattr(sources_module.PoliteHttpClient, "request", request)
        return fake

    return install


def commons_answer(items):
    pages = {}
    for i, (name, url, description, license_name) in enumerate(items):
        pages[str(i)] = {
            "title": f"File:{name}.png",
            "imageinfo": [
                {
                    "thumburl": url,
                    "descriptionurl": f"https://commons.wikimedia.org/wiki/File:{name}.png",
                    "extmetadata": {
                        "ImageDescription": {"value": description},
                        "LicenseShortName": {"value": license_name},
                        "Artist": {"value": "<a href='x'>A. Photographer</a>"},
                    },
                }
            ],
        }
    return {"query": {"pages": pages}}


def config(**kw):
    kw.setdefault("limit", 10)
    return DataCollectionConfig(topic="cats", sources=["images"], requests_per_second=20, min_image_side=64, **kw)


async def run(cfg, folder: Path, control=None):
    collector = MultiSourceCollector(cfg, image_dir=folder, control=control)
    return collector, await collector.run()


# --- Commons ------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_commons_pairs_become_an_image_text_dataset(web, tmp_path):
    api = ImageScraper.COMMONS_API
    web(
        {
            api: commons_answer(
                [
                    ("a", "https://up/a.png", "A <b>gradient</b> going right", "CC BY-SA 4.0"),
                    ("b", "https://up/b.png", "A gradient going left", "CC0"),
                    ("c", "https://up/c.png", "Blocks in a chessboard", "Public domain"),
                    ("d", "https://up/d.png", "Gradient going right again", "CC BY 4.0"),  # same picture as a
                    ("e", "https://up/e.png", "Right gradient, bigger and as jpeg", "CC BY 4.0"),  # near-duplicate
                    ("f", "https://up/f.png", "No licence stated here", "unknown"),
                ]
            ),
            "https://up/a.png": raw(picture("right")),
            "https://up/b.png": raw(picture("left")),
            "https://up/c.png": raw(picture("blocks")),
            "https://up/d.png": raw(picture("right")),
            "https://up/e.png": raw(picture("right", size=240, fmt="JPEG"), "image/jpeg"),
            "https://up/f.png": raw(picture("down")),
        }
    )
    _collector, result = await run(config(), tmp_path)
    assert sorted(d.content for d in result.documents) == [
        "A gradient going left",
        "A gradient going right",
        "Blocks in a chessboard",
    ]
    assert write_manifest(result.documents, tmp_path) == 3
    assert accepts(tmp_path)
    pairs = read_pairs(tmp_path)
    assert len(pairs) == 3
    row = next(json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines() if "left" in line)
    assert row["license"] == "CC0" and row["author"] == "A. Photographer" and row["split"] == "train"
    assert row["source"].startswith("https://commons.wikimedia.org/wiki/File:")
    assert len(list((tmp_path / "images").iterdir())) == 3


@pytest.mark.asyncio
async def test_unlicensed_images_are_kept_only_when_allowed(web, tmp_path):
    api = ImageScraper.COMMONS_API
    answer = commons_answer([("f", "https://up/f.png", "A gradient going down", "")])
    web({api: answer, "https://up/f.png": raw(picture("down"))})
    _c, result = await run(config(), tmp_path / "off")
    assert result.documents == []
    _c, result = await run(config(allow_unlicensed=True), tmp_path / "on")
    assert [d.metadata["license"] for d in result.documents] == ["unknown"]


@pytest.mark.asyncio
async def test_content_type_size_and_dimension_limits(web, tmp_path):
    api = ImageScraper.COMMONS_API
    items = [
        ("gif", "https://up/1", "Declared as a gif picture", "CC0"),
        ("lie", "https://up/2", "Declared jpeg but really png", "CC0"),
        ("tiny", "https://up/3", "A picture that is too small", "CC0"),
        ("big", "https://up/4", "A download over the byte cap", "CC0"),
        ("junk", "https://up/5", "Bytes that are not an image", "CC0"),
        ("ok", "https://up/6", "A fine picture of blocks", "CC0"),
    ]
    web(
        {
            api: commons_answer(items),
            "https://up/1": raw(picture("right"), "image/gif"),
            "https://up/2": raw(picture("left"), "image/jpeg"),
            "https://up/3": raw(picture("down", size=32)),
            "https://up/4": raw(b"x" * 20_000),
            "https://up/5": raw(b"not an image at all", "image/png"),
            "https://up/6": raw(picture("blocks")),
        }
    )
    cfg = config(max_image_bytes=10_000)
    _c, result = await run(cfg, tmp_path)
    assert [d.content for d in result.documents] == ["A fine picture of blocks"]


# --- pages --------------------------------------------------------------------------------------------------------

PAGE = "https://site.test/gallery"
HTML = """<html><head><link rel="license" href="https://creativecommons.org/licenses/by/4.0/"></head><body>
<figure><img src="/a.png" alt="short"><figcaption>A gradient going right across the frame</figcaption></figure>
<img src="b.png" alt="A gradient going left across the frame">
<img src="c.png" alt="x">
<img src="data:image/png;base64,AAAA" alt="An inline picture should be skipped">
</body></html>"""


@pytest.mark.asyncio
async def test_page_source_reads_figcaption_and_alt_and_the_page_licence(web, tmp_path):
    web(
        {
            "https://site.test/robots.txt": "User-agent: *\nAllow: /\n",
            PAGE: HTML,
            "https://site.test/a.png": raw(picture("right")),
            "https://site.test/b.png": raw(picture("left")),
        }
    )
    _c, result = await run(config(image_pages=[PAGE]), tmp_path)
    assert sorted(d.content for d in result.documents) == [
        "A gradient going left across the frame",
        "A gradient going right across the frame",
    ]
    assert {d.metadata["license"] for d in result.documents} == {"https://creativecommons.org/licenses/by/4.0/"}


@pytest.mark.asyncio
async def test_page_without_a_licence_is_skipped_unless_allowed(web, tmp_path):
    html = HTML.replace('<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">', "")
    responses = {
        "https://site.test/robots.txt": "User-agent: *\nAllow: /\n",
        PAGE: html,
        "https://site.test/a.png": raw(picture("right")),
        "https://site.test/b.png": raw(picture("left")),
    }
    web(responses)
    _c, result = await run(config(image_pages=[PAGE]), tmp_path / "off")
    assert result.documents == []
    _c, result = await run(config(image_pages=[PAGE], allow_unlicensed=True), tmp_path / "on")
    assert len(result.documents) == 2


@pytest.mark.asyncio
async def test_robots_txt_and_noai_opt_outs_are_honoured(web, tmp_path):
    noai = HTML.replace("<head>", '<head><meta name="robots" content="noai, noimageai">')
    fake = web(
        {
            "https://blocked.test/robots.txt": "User-agent: *\nDisallow: /\n",
            "https://blocked.test/p": HTML,
            "https://optout.test/p": noai,
            "https://optout.test/robots.txt": "User-agent: *\nAllow: /\n",
            "https://optout.test/a.png": raw(picture("right")),
        }
    )
    _c, result = await run(config(image_pages=["https://blocked.test/p", "https://optout.test/p"]), tmp_path)
    assert result.documents == []
    assert "https://blocked.test/p" not in fake.requested  # robots.txt was read, the page was not
    assert "https://optout.test/a.png" not in fake.requested


@pytest.mark.asyncio
async def test_an_image_with_an_x_robots_tag_is_skipped(web, tmp_path):
    web(
        {
            "https://site.test/robots.txt": "User-agent: *\nAllow: /\n",
            PAGE: HTML,
            "https://site.test/a.png": raw(picture("right"), **{"x-robots-tag": "noimageai"}),
            "https://site.test/b.png": raw(picture("left")),
        }
    )
    _c, result = await run(config(image_pages=[PAGE]), tmp_path)
    assert [d.content for d in result.documents] == ["A gradient going left across the frame"]


@pytest.mark.asyncio
async def test_image_files_disallowed_by_robots_are_not_fetched(web, tmp_path):
    fake = web(
        {
            "https://site.test/robots.txt": "User-agent: *\nDisallow: /a.png\n",
            PAGE: HTML,
            "https://site.test/a.png": raw(picture("right")),
            "https://site.test/b.png": raw(picture("left")),
        }
    )
    _c, result = await run(config(image_pages=[PAGE]), tmp_path)
    assert "https://site.test/a.png" not in fake.requested
    assert len(result.documents) == 1


# --- filter, stop, config -----------------------------------------------------------------------------------------


def test_unknown_or_unloadable_filters_fail_closed(tmp_path):
    with pytest.raises(ImageFilterError, match="Unknown image filter"):
        get_filter("missing")

    def broken(_model: str):
        raise OSError("no such model")

    with pytest.raises(ImageFilterError, match="could not be loaded"):
        ClassifierFilter("some/model", {"nsfw"}, 0.5, loader=broken)
    with pytest.raises(ImageFilterError):
        MultiSourceCollector(config(image_filter="missing"), image_dir=tmp_path)


def test_classifier_filter_rejects_flagged_images():
    def loader(_model: str):
        return lambda image: [{"label": "normal", "score": 0.2}, {"label": "nsfw", "score": 0.8}]

    flagged = ClassifierFilter("m", {"nsfw"}, 0.5, loader=loader)
    assert "nsfw" in (flagged.check(Image.new("RGB", (8, 8))) or "")
    lenient = ClassifierFilter("m", {"nsfw"}, 0.9, loader=loader)
    assert lenient.check(Image.new("RGB", (8, 8))) is None


@pytest.mark.asyncio
async def test_the_filter_runs_on_every_image(web, tmp_path, monkeypatch):
    api = ImageScraper.COMMONS_API
    web(
        {
            api: commons_answer([("a", "https://up/a", "A gradient going right", "CC0")]),
            "https://up/a": raw(picture("right")),
        }
    )

    class Reject:
        def check(self, image):
            return "the safety filter flagged it as test"

    monkeypatch.setattr(image_scraper, "get_filter", lambda name: Reject())
    _c, result = await run(config(), tmp_path)
    assert result.documents == []


@pytest.mark.asyncio
async def test_stop_keeps_the_pairs_collected_so_far(web, tmp_path):
    api = ImageScraper.COMMONS_API
    kinds = ["right", "left", "down", "blocks"]
    items = [(k, f"https://up/{k}", f"A {k} picture of a test image", "CC0") for k in kinds]
    web({api: commons_answer(items), **{f"https://up/{k}": raw(picture(k)) for k in kinds}})
    state = {"stop": False}

    def control(scraper_id):
        return "stopped" if state["stop"] and scraper_id == "images" else None

    collector = MultiSourceCollector(config(max_concurrency=1), image_dir=tmp_path, control=control)
    scraper = collector.scrapers[0]
    real = scraper._fetch_image

    async def fetch_then_stop(item):
        await real(item)
        if scraper.collected >= 2:
            state["stop"] = True

    scraper._fetch_image = fetch_then_stop
    result = await collector.run()
    assert 2 <= len(result.documents) < 4
    assert scraper.stopped_by_user
    assert len(list((tmp_path / "images").iterdir())) == len(result.documents)


def test_images_run_on_their_own_and_pages_must_be_urls():
    with pytest.raises(ValueError, match="on its own"):
        DataCollectionConfig(topic="x", sources=["images", "wikipedia"]).resolved_sources()
    with pytest.raises(ValueError, match="http"):
        DataCollectionConfig(topic="x", sources=["images"], image_pages=["file:///etc/passwd"])
    everything = DataCollectionConfig(topic="x", source="all").resolved_sources()
    assert everything[0] == "web" and "images" not in everything and "wikipedia" in everything


def test_commons_answer_parsing():
    parsed = commons_images(commons_answer([("a_b", "https://up/a", "", "CC0")]))
    assert parsed[0].caption == "a b" and parsed[0].license == "CC0"


@pytest.mark.asyncio
async def test_the_stage_output_is_the_image_text_dataset_folder(web, monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from backend.common.job_models import DataCollectionJob
    from backend.core.features.stages.data_collection import DataCollectionHandler
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.platform.config import settings

    api = ImageScraper.COMMONS_API
    web(
        {
            api: commons_answer([("a", "https://up/a", "A gradient going right", "CC0")]),
            "https://up/a": raw(picture("right")),
        }
    )
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(base_handler.manager, "broadcast_to_all_clients", AsyncMock())
    monkeypatch.setattr(base_handler.manager, "notify_job_update", AsyncMock())

    result = await DataCollectionHandler().execute(DataCollectionJob(config=config()))

    folder = Path(result["output_path"])
    assert folder.is_dir() and accepts(folder)
    assert [p.caption for p in read_pairs(folder)] == ["A gradient going right"]


BUSY = {"error": {"code": "cirrussearch-too-busy-error", "info": "Search is currently too busy."}}


def commons_sequence(monkeypatch, answers):
    """Answer each Commons API call with the next of ``answers`` (the picture downloads with the picture itself)."""
    calls: list[str] = []
    answers = list(answers)

    async def request(self, url, *, as_json=False, as_bytes=False, **kwargs):
        calls.append(url)
        if url == ImageScraper.COMMONS_API:
            return answers.pop(0), url
        if url.endswith("robots.txt"):
            raise HttpError(url, 404)
        return raw(picture("right")), url

    monkeypatch.setattr(sources_module.PoliteHttpClient, "request", request)
    monkeypatch.setattr(ImageScraper, "COMMONS_BUSY_WAIT_SECONDS", 0.0)
    return calls


@pytest.mark.asyncio
async def test_a_busy_commons_search_is_retried_not_read_as_no_results(monkeypatch, tmp_path):
    answer = commons_answer([("a", "https://up/a.png", "A gradient going right", "CC0")])
    calls = commons_sequence(monkeypatch, [BUSY, BUSY, answer])
    _collector, result = await run(config(), tmp_path)
    assert [d.content for d in result.documents] == ["A gradient going right"]
    assert calls.count(ImageScraper.COMMONS_API) == 3


@pytest.mark.asyncio
async def test_a_commons_error_fails_the_scraper_with_the_reason(monkeypatch, tmp_path):
    bad = {"error": {"code": "badvalue", "info": "Unrecognized value for parameter"}}
    calls = commons_sequence(monkeypatch, [bad])
    _collector, result = await run(config(), tmp_path)
    scraper = result.snapshot["scrapers"][0]
    assert scraper["state"] == "failed" and "badvalue" in scraper["last_error"]
    assert calls.count(ImageScraper.COMMONS_API) == 1  # a bad request is not retried


@pytest.mark.asyncio
async def test_a_commons_search_busy_every_time_gives_up_with_the_reason(monkeypatch, tmp_path):
    commons_sequence(monkeypatch, [BUSY] * (ImageScraper.COMMONS_BUSY_RETRIES + 1))
    _collector, result = await run(config(), tmp_path)
    assert "too-busy" in result.snapshot["scrapers"][0]["last_error"]
