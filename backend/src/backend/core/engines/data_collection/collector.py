"""Runs several source scrapers concurrently for one topic."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import Document
from .config import DataCollectionConfig
from .progress import CollectionTracker, SnapshotCallback
from .sources import SCRAPER_CLASSES, CollectionContext

logger = logging.getLogger(__name__)


@dataclass
class CollectionResult:
    documents: list[Document]
    snapshot: dict[str, Any]
    per_source: list[dict[str, Any]]


class MultiSourceCollector:
    """
    Collects documents about ``config.topic`` from every configured source at
    once. Each scraper gets an equal share of ``config.limit``; all stop as
    soon as the overall limit is reached.
    """

    def __init__(
        self,
        config: DataCollectionConfig,
        on_snapshot: SnapshotCallback | None = None,
        control: Callable[[str | None], str | None] | None = None,
        image_dir: Path | None = None,
        hub_token: str = "",
    ) -> None:
        """
        `control(scraper_id)` returns "paused", "stopped" or None for one
        scraper; `control(None)` gives the state of the whole step.
        `hub_token` is the token itself; only the Hugging Face scraper sends it.
        """
        if not config.topic.strip():
            raise ValueError("A topic is required for data collection")
        self.config = config
        self.sources = config.resolved_sources()
        self.tracker = CollectionTracker(config.topic, config.limit, on_snapshot=on_snapshot)
        settings = {
            "timeout": config.timeout,
            "max_depth": config.max_depth,
            "max_concurrency": config.max_concurrency,
            "requests_per_second": config.requests_per_second,
            "hf_dataset": config.hf_dataset,
            "hf_config": config.hf_config,
            "hf_split": config.hf_split,
            "hf_text_field": config.hf_text_field,
            "image_dir": str(image_dir) if image_dir else "",
            "image_pages": config.image_pages,
            "allow_unlicensed": config.allow_unlicensed,
            "min_image_side": config.min_image_side,
            "max_image_bytes": config.max_image_bytes,
            "image_filter": config.image_filter,
            **config.additional_params,
        }
        self.ctx = CollectionContext(config.topic, config.limit, self.tracker, settings, hub_token)
        quota = max(1, math.ceil(config.limit / len(self.sources)))
        self.scrapers = [SCRAPER_CLASSES[name](self.ctx, quota) for name in self.sources]
        self._control = control or (lambda scraper_id: None)
        self.ctx.control = self._control

    async def run(self) -> CollectionResult:
        tasks = [asyncio.create_task(s.run(), name=f"scraper-{s.id}") for s in self.scrapers]
        limit_watch = asyncio.create_task(self.ctx.limit_reached.wait())
        heartbeat = asyncio.create_task(self._heartbeat())
        try:
            # Stop every scraper as soon as the overall limit is reached.
            await asyncio.wait([*tasks, limit_watch], return_when=asyncio.FIRST_COMPLETED)
            while not all(t.done() for t in tasks):
                if self.ctx.limit_reached.is_set():
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    break
                await asyncio.wait(
                    [*[t for t in tasks if not t.done()], limit_watch], return_when=asyncio.FIRST_COMPLETED
                )
            await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.tracker.finish("cancelled")
            raise
        finally:
            limit_watch.cancel()
            heartbeat.cancel()

        failed = all(s.status.state == "failed" for s in self.scrapers)
        state = "failed" if failed or not self.ctx.documents else "completed"
        snapshot = await self.tracker.finish(state)
        return CollectionResult(self.ctx.documents, snapshot, self.tracker.summary())

    async def _heartbeat(self, interval: float = 2.0) -> None:
        """Keep the UI's elapsed time moving during long downloads."""
        while True:
            await asyncio.sleep(interval)
            try:
                self.tracker.control = self._control(None)
            except Exception:
                logger.debug("Collection heartbeat: could not read the run controls", exc_info=True)
                self.tracker.control = None
            await self.tracker.touch()


def save_documents(documents: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump([json.loads(d.model_dump_json()) for d in documents], f, ensure_ascii=False)
