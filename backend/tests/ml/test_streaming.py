"""Streaming record sources: S3 shards one at a time and a Hugging Face stream, with fake clients (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.core.engines.ml.modalities.text.corpus import load_texts
from backend.core.engines.ml.runtime import records, streaming
from backend.core.platform.config import settings


class FakeS3:
    """An object store of shards; records how many shard files existed at once."""

    def __init__(self, shards: dict[str, str]) -> None:
        self.shards, self.downloaded, self.live = shards, [], 0
        self.max_live = 0
        self.seen: list[Path] = []

    def list_objects_v2(self, Bucket: str, Prefix: str, **kwargs: Any) -> dict[str, Any]:
        keys = sorted(k for k in self.shards if k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def download_file(self, bucket: str, key: str, target: str) -> None:
        for old in self.seen:
            assert not old.exists(), "the previous shard was removed before the next download"
        Path(target).write_text(self.shards[key], encoding="utf-8")
        self.seen.append(Path(target))
        self.downloaded.append(key)


SHARDS = {
    "corpus/part-0.jsonl": "\n".join(json.dumps({"text": f"document number {i} " * 3}) for i in range(3)),
    "corpus/part-1.jsonl": "\n".join(json.dumps({"text": f"another document {i} " * 3}) for i in range(3)),
    "corpus/_SUCCESS": "",
}


def test_s3_stream_reads_shards_one_at_a_time_and_stops_at_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "S3_BUCKET", "platform")
    fake = FakeS3(SHARDS)
    stream = streaming.open_stream("s3://platform/corpus/", s3_client=fake)
    assert stream is not None
    assert len(streaming.take(stream, 4)) == 4 and fake.downloaded == ["corpus/part-0.jsonl", "corpus/part-1.jsonl"]
    first_only = FakeS3(SHARDS)
    streaming.take(streaming.open_stream("s3://platform/corpus/", s3_client=first_only), 2)  # type: ignore[arg-type]
    assert first_only.downloaded == ["corpus/part-0.jsonl"]  # the second shard was never fetched


def test_only_the_platform_bucket_can_be_streamed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "S3_BUCKET", "platform")
    with pytest.raises(records.CorpusError, match="Only the platform's bucket"):
        streaming.open_stream("s3://someone-elses/data", s3_client=FakeS3({}))
    with pytest.raises(records.CorpusError, match=r"'\.\.'"):
        streaming.open_stream("s3://platform/a/../b", s3_client=FakeS3({}))
    assert streaming.open_stream("/var/data/x.jsonl") is None


def test_hub_stream_uses_the_datasets_streaming_api() -> None:
    calls: list[tuple[str, str, bool]] = []

    def load_dataset(ref: str, split: str, streaming: bool) -> list[dict[str, Any]]:
        calls.append((ref, split, streaming))
        return [{"text": "a long enough sentence about streaming", "id": i} for i in range(5)]

    stream = streaming.open_stream("hf://owner/name:test", datasets_module=SimpleNamespace(load_dataset=load_dataset))
    assert stream is not None and len(streaming.take(stream, 3)) == 3
    assert calls == [("owner/name", "test", True)]
    with pytest.raises(records.CorpusError, match="not a Hugging Face dataset id"):
        streaming.open_stream("hf://../etc")


def test_load_texts_reads_a_streamed_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "S3_BUCKET", "platform")
    fake = FakeS3(SHARDS)
    monkeypatch.setattr(streaming, "_s3_client", lambda: fake)
    texts = load_texts("s3://platform/corpus/", field="text", min_chars=5)
    assert len(texts) == 6 and texts[0].startswith("document number 0")
