"""
Multi-scraper data collection: quotas, limits, dedup, cancellation and the
live status sent to the UI. Uses fake scrapers, so no network is needed.
"""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from backend.common.job_models import DataCollectionJob
from backend.core.engines.data_collection import collector as collector_module
from backend.core.engines.data_collection import sources as sources_module
from backend.core.engines.data_collection.collector import MultiSourceCollector
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.engines.data_collection.sources import FETCHING, SourceScraper
from backend.core.pipeline.engine.control import PAUSED, STOPPED


def make_fake(scraper_id, kind="web", items=10, delay=0.01, fail_after=None, content_fn=None):
    """Build a fake scraper class that yields `items` documents."""

    class Fake(SourceScraper):
        id, name = scraper_id, scraper_id.title()
        min_chars = 10
        attempted_items = 0

        async def collect(self):
            await self.report(activity="searching", found=items, state=FETCHING)

            async def fetch(i):
                await asyncio.sleep(delay)
                type(self).attempted_items += 1
                if fail_after is not None and i >= fail_after:
                    raise RuntimeError(f"{scraper_id} broke")
                await self.report(activity=f"item {i}", current_url=f"https://{scraper_id}/{i}", inc_attempted=1)
                text = content_fn(i) if content_fn else f"{scraper_id} document number {i} " * 5
                await self.add_document(text, {"title": f"{scraper_id}-{i}"}, f"{scraper_id}-{i}")

            await self.fetch_each(list(range(items)), fetch)

    Fake.kind = kind
    return Fake


@pytest.fixture
def fake_sources(monkeypatch):
    """Replace the real scrapers; returns a function to register fakes."""
    registry = {}
    monkeypatch.setattr(sources_module, "SCRAPER_CLASSES", registry)
    monkeypatch.setattr(collector_module, "SCRAPER_CLASSES", registry)
    import backend.core.engines.data_collection.config as config_module

    def register(*fakes):
        for f in fakes:
            registry[f.id] = f
        monkeypatch.setattr(config_module, "AVAILABLE_SOURCES", tuple(registry))

    return register


def config(sources, limit, **kw):
    return DataCollectionConfig(topic="test topic", sources=sources, limit=limit, requests_per_second=20, **kw)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_legacy_source_values_expand_to_scrapers():
    assert DataCollectionConfig(source="web").resolved_sources() == ["wikipedia", "web"]
    assert DataCollectionConfig(source="books").resolved_sources() == ["gutenberg", "openlibrary"]
    assert DataCollectionConfig(sources="arxiv, wikipedia").resolved_sources() == ["arxiv", "wikipedia"]
    with pytest.raises(ValueError, match="Unknown data source"):
        DataCollectionConfig(sources=["twitter"]).resolved_sources()


# ---------------------------------------------------------------------------
# Collector behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sources_share_the_limit_and_stop_exactly_at_it(fake_sources):
    fake_sources(make_fake("alpha"), make_fake("beta"))
    result = await MultiSourceCollector(config(["alpha", "beta"], limit=10)).run()

    assert len(result.documents) == 10
    by_source = {s["source"]: s["collected"] for s in result.per_source}
    assert by_source == {"alpha": 5, "beta": 5}
    assert result.snapshot["state"] == "completed"
    assert result.snapshot["progress"] == 100.0


@pytest.mark.asyncio
async def test_failed_source_leaves_its_share_to_the_others(fake_sources):
    fake_sources(make_fake("alpha", items=20), make_fake("broken", fail_after=0, delay=0.001))
    result = await MultiSourceCollector(config(["alpha", "broken"], limit=10)).run()

    states = {s["source"]: s for s in result.per_source}
    assert states["broken"]["collected"] == 0
    assert states["broken"]["errors"] > 0
    # alpha picked up broken's unused share instead of stopping at 5.
    assert states["alpha"]["collected"] == 10
    assert len(result.documents) == 10


@pytest.mark.asyncio
async def test_slow_sources_are_stopped_when_the_limit_is_reached(fake_sources):
    fake_sources(make_fake("fast", items=50, delay=0.001), make_fake("slow", items=50, delay=5))
    result = await asyncio.wait_for(MultiSourceCollector(config(["fast", "slow"], limit=8)).run(), 15)

    assert len(result.documents) == 8
    slow = next(s for s in result.per_source if s["source"] == "slow")
    assert slow["state"] == "done"  # stopped cleanly, not failed or cancelled


@pytest.mark.asyncio
async def test_duplicate_content_is_rejected(fake_sources):
    same_text = lambda i: "identical text that appears on every page " * 3
    fake_sources(make_fake("alpha", items=5, content_fn=same_text))
    result = await MultiSourceCollector(config(["alpha"], limit=5)).run()

    assert len(result.documents) == 1
    assert result.per_source[0]["rejected"] == 4


@pytest.mark.asyncio
async def test_cancelling_marks_every_running_scraper_cancelled(fake_sources):
    fake_sources(make_fake("alpha", items=50, delay=1), make_fake("beta", items=50, delay=1))
    snapshots = []
    run = asyncio.create_task(
        MultiSourceCollector(config(["alpha", "beta"], limit=100), on_snapshot=snapshots.append).run()
    )
    await asyncio.sleep(0.3)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    final = snapshots[-1]
    assert final["state"] == "cancelled"
    assert {s["state"] for s in final["scrapers"]} == {"cancelled"}


@pytest.mark.asyncio
async def test_snapshots_describe_each_scraper_live(fake_sources):
    fake_sources(make_fake("wiki", kind="encyclopedia"), make_fake("books", kind="book"))
    snapshots = []
    await MultiSourceCollector(config(["wiki", "books"], limit=6), on_snapshot=snapshots.append).run()

    assert len(snapshots) >= 3
    running = [s for s in snapshots if s["state"] == "running"]
    assert any(sc["state"] == "fetching" for s in running for sc in s["scrapers"])
    final = snapshots[-1]
    assert final["state"] == "completed"
    assert final["total_collected"] == 6
    kinds = {sc["id"]: sc["kind"] for sc in final["scrapers"]}
    assert kinds == {"wiki": "encyclopedia", "books": "book"}
    for sc in final["scrapers"]:
        assert sc["collected"] == 3 and sc["attempted"] >= 3 and sc["finished_at"]
    assert final["events"], "activity feed should not be empty"
    # Progress never goes backwards.
    progress = [s["progress"] for s in snapshots]
    assert progress == sorted(progress)


# ---------------------------------------------------------------------------
# Handler: what the UI receives and what is saved
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handler_streams_progress_and_saves_documents(fake_sources, monkeypatch, tmp_path):
    from backend.core.features.stages.data_collection import DataCollectionHandler
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.platform.config import settings

    fake_sources(make_fake("alpha"), make_fake("beta"))
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    broadcast = AsyncMock()
    monkeypatch.setattr(base_handler.manager, "broadcast_to_all_clients", broadcast)
    monkeypatch.setattr(base_handler.manager, "notify_job_update", AsyncMock())

    job = DataCollectionJob(config=config(["alpha", "beta"], limit=6))
    job.node_id = "collect-1"
    result = await DataCollectionHandler().execute(job)

    assert result["count"] == 6
    # Written in the job's project folder (ISS-0416); a job outside a run is in the default project.
    saved = json.loads((tmp_path / "raw" / "default" / f"{job.job_id}.json").read_text())
    assert len(saved) == 6
    messages = [c.args[0] for c in broadcast.await_args_list]
    assert messages and all(m["type"] == "collection_progress" for m in messages)
    assert messages[-1]["job_id"] == str(job.job_id)
    assert messages[-1]["node_id"] == "collect-1"
    assert messages[-1]["data"]["state"] == "completed"
    assert job.metadata["collection_status"]["total_collected"] == 6
    assert job.status.value == "completed"
    assert job.result["count"] == 6
    assert result["output_path"].startswith("/")


@pytest.mark.asyncio
async def test_handler_fails_when_nothing_is_collected(fake_sources, monkeypatch, tmp_path):
    from backend.core.features.stages.data_collection import DataCollectionHandler
    from backend.core.pipeline.engine.handlers import base_handler
    from backend.core.platform.config import settings

    fake_sources(make_fake("broken", fail_after=0))
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(base_handler.manager, "broadcast_to_all_clients", AsyncMock())
    monkeypatch.setattr(base_handler.manager, "notify_job_update", AsyncMock())

    with pytest.raises(RuntimeError, match="No documents collected"):
        await DataCollectionHandler().execute(DataCollectionJob(config=config(["broken"], limit=5)))


@pytest.mark.asyncio
async def test_scraper_waits_at_its_share_and_resumes_when_another_fails_late(fake_sources):
    """alpha fills its share fast; beta fails later; alpha then fills beta's share."""
    fake_sources(make_fake("alpha", items=30, delay=0.01), make_fake("beta", items=5, delay=0.5, fail_after=0))
    snapshots = []
    result = await asyncio.wait_for(
        MultiSourceCollector(config(["alpha", "beta"], limit=10), on_snapshot=snapshots.append).run(), 20
    )

    alpha_states = [next(sc["state"] for sc in s["scrapers"] if sc["id"] == "alpha") for s in snapshots]
    assert "waiting" in alpha_states, "alpha should wait at its share while beta is still running"
    by_source = {s["source"]: s["collected"] for s in result.per_source}
    assert by_source == {"alpha": 10, "beta": 0}
    assert len(result.documents) == 10


@pytest.mark.asyncio
async def test_in_flight_fetches_never_exceed_concurrency(fake_sources):
    in_flight = {"now": 0, "max": 0}

    class Counting(SourceScraper):
        id, name, kind = "counting", "Counting", "web"
        min_chars = 10

        async def collect(self):
            async def fetch(i):
                in_flight["now"] += 1
                in_flight["max"] = max(in_flight["max"], in_flight["now"])
                await asyncio.sleep(0.02)
                in_flight["now"] -= 1
                await self.add_document(f"document {i} " * 10, {}, str(i))

            await self.fetch_each(list(range(40)), fetch)

    fake_sources(Counting)
    result = await MultiSourceCollector(config(["counting"], limit=12, max_concurrency=3)).run()
    assert len(result.documents) == 12
    assert in_flight["max"] <= 3


def test_topic_stems_match_word_variants():
    from backend.core.engines.data_collection.sources import topic_stems

    text = "volcanic eruptions and volcano monitoring by machine-learned models in case study"
    assert all(k in text for k in topic_stems("volcanoes"))
    assert all(k in text for k in topic_stems("case studies"))
    assert not all(k in "a page about google accounts" for k in topic_stems("volcanoes"))


# ---------------------------------------------------------------------------
# Pause / stop (user controls)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stopped_scraper_keeps_documents_and_others_take_its_share(fake_sources):
    fake_sources(make_fake("alpha", items=30, delay=0.05), make_fake("beta", items=30, delay=0.05))
    state = {}
    collector = MultiSourceCollector(
        config(["alpha", "beta"], limit=24, max_concurrency=1), control=lambda sid: state.get(sid)
    )

    async def stop_alpha_after_two():
        while collector.scrapers[0].collected < 2:
            await asyncio.sleep(0.005)
        state["alpha"] = STOPPED

    stopper = asyncio.create_task(stop_alpha_after_two())
    result = await collector.run()
    await stopper

    by_source = {s["source"]: (s["state"], s["collected"]) for s in result.per_source}
    assert by_source["alpha"][0] == "stopped"
    assert 2 <= by_source["alpha"][1] < 12
    assert by_source["beta"] == ("done", 24 - by_source["alpha"][1])  # took alpha's unused share
    assert len(result.documents) == 24
    assert result.snapshot["state"] == "completed"


@pytest.mark.asyncio
async def test_paused_scraper_collects_nothing_until_resumed(fake_sources):
    fake_sources(make_fake("alpha", items=10, delay=0.01))
    state = {"alpha": PAUSED}
    snapshots = []
    collector = MultiSourceCollector(
        config(["alpha"], limit=5), on_snapshot=snapshots.append, control=lambda sid: state.get(sid)
    )
    run = asyncio.create_task(collector.run())
    await asyncio.sleep(0.8)
    assert collector.scrapers[0].collected == 0
    assert collector.tracker.scrapers["alpha"].state == "paused"

    state.clear()
    result = await asyncio.wait_for(run, 10)
    assert len(result.documents) == 5
    messages = [e["message"] for e in result.snapshot["events"]]
    assert "Paused" in messages and "Resumed" in messages


@pytest.mark.asyncio
async def test_stopping_the_whole_step_stops_every_scraper(fake_sources):
    fake_sources(make_fake("alpha", items=50, delay=0.02), make_fake("beta", items=50, delay=0.02))
    state = {"step": None}
    collector = MultiSourceCollector(config(["alpha", "beta"], limit=100), control=lambda sid: state["step"])
    run = asyncio.create_task(collector.run())
    await asyncio.sleep(0.15)
    state["step"] = STOPPED
    result = await asyncio.wait_for(run, 10)

    assert {s["state"] for s in result.per_source} == {"stopped"}
    assert 0 < len(result.documents) < 100
