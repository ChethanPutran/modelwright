"""ISS-0081: the Hugging Face source reads a gated dataset with a token taken from a project secret."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from backend.core.engines.data_collection import sources
from backend.core.engines.data_collection.collector import MultiSourceCollector
from backend.core.engines.data_collection.config import DataCollectionConfig
from backend.core.pipeline.engine.stage_catalog import stage_catalog

TOKEN = "hf_fake_token_value"
TEXT = "A row of the gated dataset that is long enough to be kept as a document. "


def _config(**extra: Any) -> DataCollectionConfig:
    return DataCollectionConfig(topic="x", limit=2, hf_dataset="org/gated", **extra)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """A dataset viewer that answers only requests with the token; records the Authorization header of each."""
    seen: list[str | None] = []

    async def request(self: Any, url: str, **kwargs: Any) -> tuple[Any, str]:
        authorization = self.session.headers.get("Authorization")
        seen.append(authorization)
        if authorization != f"Bearer {TOKEN}":
            raise sources.HttpError(url, 401)
        if url.endswith("/splits"):
            return {"splits": [{"config": "default", "split": "train"}]}, url
        start = kwargs["params"]["offset"]
        return {"rows": [{"row": {"text": f"{TEXT}{i}"}} for i in range(start, start + 2)]}, url

    monkeypatch.setattr(sources.PoliteHttpClient, "request", request)
    return seen


@pytest.mark.asyncio
async def test_the_token_is_sent_and_stays_out_of_what_is_shown(hub: list[str | None]) -> None:
    collector = MultiSourceCollector(_config(sources=["huggingface"]), hub_token=TOKEN)
    result = await collector.run()
    assert len(result.documents) == 2 and set(hub) == {f"Bearer {TOKEN}"}
    assert TOKEN not in repr((collector.ctx.settings, result.snapshot, result.per_source, result.documents))


@pytest.mark.asyncio
async def test_a_refused_dataset_says_that_it_needs_a_token(hub: list[str | None]) -> None:
    result = await MultiSourceCollector(_config(sources=["huggingface"])).run()
    assert not result.documents and "needs a Hub token" in str(result.per_source[0]["last_error"])


def test_only_the_hugging_face_source_gets_the_token() -> None:
    collector = MultiSourceCollector(_config(sources=["wikipedia", "huggingface"]), hub_token=TOKEN)
    assert [bool(s.request_headers()) for s in collector.scrapers] == [False, True]


def test_the_setting_takes_a_reference_and_shows_with_the_source() -> None:
    assert _config(hub_token="secret://HF_TOKEN").hub_token == "secret://HF_TOKEN"
    with pytest.raises(ValidationError) as refused:
        _config(hub_token=TOKEN)
    assert "secret://NAME" in str(refused.value.errors()[0]["msg"])
    stage = next(s for s in stage_catalog() if s["id"] == "data_collection")
    (field,) = [f for f in stage["advancedFields"] if f["key"] == "hub_token"]
    assert field["showWhen"] == {"sources": ["huggingface"]}
