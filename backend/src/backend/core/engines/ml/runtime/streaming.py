"""Streaming record sources: read a remote or large dataset record by record without a full local copy.

A ``RecordStream`` yields records (dicts) one at a time. Two sources are built:

- ``s3://<bucket>/<prefix>``: the shards (``.jsonl``, ``.json``, ``.parquet``, ``.csv``, ``.txt``) under the prefix,
  downloaded one at a time into a temporary file that is deleted before the next, so at most one shard is on disk.
  Only the artifact store's bucket (``S3_BUCKET``) is readable, with the artifact store's credentials: a stage input
  must not borrow them for another bucket.
- ``hf://<owner>/<name>[:<split>]``: a Hugging Face dataset through ``datasets.load_dataset(streaming=True)``.

``open_stream(spec)`` returns the stream for such a path and None for a local one. ``load_records`` (``records.py``)
uses it, bounded by ``limit`` (or ``DEFAULT_STREAM_LIMIT``), so a trainer that needs a list of texts holds the
records, never a copy of the dataset on disk. The S3 client and the ``datasets`` module are injectable for tests.
"""

from __future__ import annotations

import logging
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from backend.core.engines.ml.runtime.records import DATA_SUFFIXES, CorpusError, _read_file

logger = logging.getLogger(__name__)

DEFAULT_STREAM_LIMIT = 200_000
STREAM_SCHEMES = ("s3://", "hf://")
_HF_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})?$")


class RecordStream(Protocol):
    """An iterable of records that can be read once, front to back."""

    def __iter__(self) -> Iterator[dict[str, Any]]: ...


def is_stream_spec(path: str) -> bool:
    return str(path).startswith(STREAM_SCHEMES)


class S3ShardStream:
    """The shards under ``s3://bucket/prefix``, one on disk at a time."""

    def __init__(self, bucket: str, prefix: str, client: Any, split: str | None = None) -> None:
        self.bucket, self.prefix, self.client, self.split = bucket, prefix, client, split

    def shards(self) -> list[str]:
        """Object keys of the data shards, in name order (those with the split in the name, when one is asked for)."""
        keys: list[str] = []
        token: str | None = None
        while True:
            page = self.client.list_objects_v2(
                Bucket=self.bucket, Prefix=self.prefix, **({"ContinuationToken": token} if token else {})
            )
            keys += [o["Key"] for o in page.get("Contents", []) if Path(o["Key"]).suffix.lower() in DATA_SUFFIXES]
            token = page.get("NextContinuationToken") if page.get("IsTruncated") else None
            if not token:
                break
        keys = sorted(k for k in keys if not Path(k).name.startswith(("_", ".")))
        if self.split:
            named = [k for k in keys if self.split in Path(k).stem]
            keys = named or keys
        if not keys:
            raise CorpusError(f"No data shards under s3://{self.bucket}/{self.prefix}")
        return keys

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for key in self.shards():
            with tempfile.TemporaryDirectory(prefix="shard-") as scratch:
                target = Path(scratch) / Path(key).name
                self.client.download_file(self.bucket, key, str(target))
                logger.info("Streaming shard s3://%s/%s", self.bucket, key)
                yield from _read_file(target)


class HubStream:
    """A Hugging Face dataset split read with ``datasets`` streaming (nothing is cached to disk)."""

    def __init__(self, ref: str, split: str, module: Any = None) -> None:
        self.ref, self.split, self.module = ref, split, module

    def __iter__(self) -> Iterator[dict[str, Any]]:
        module = self.module
        if module is None:
            try:
                import datasets
            except ImportError as exc:
                raise CorpusError("The datasets package is not installed on the server") from exc
            module = datasets
        for record in module.load_dataset(self.ref, split=self.split, streaming=True):
            yield dict(record)


def _s3_client() -> Any:
    import boto3

    from backend.core.platform.config import settings

    return boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT_URL or None,
        region_name=settings.S3_REGION,
        aws_access_key_id=settings.S3_ACCESS_KEY_ID or None,
        aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY or None,
    )


def open_stream(
    spec: str, split: str | None = None, s3_client: Any = None, datasets_module: Any = None
) -> RecordStream | None:
    """The stream a ``s3://`` or ``hf://`` path names; None for a local path."""
    if spec.startswith("s3://"):
        from backend.core.platform.config import settings

        bucket, _, prefix = spec[len("s3://") :].partition("/")
        if bucket != settings.S3_BUCKET:
            raise CorpusError(f"Only the platform's bucket ({settings.S3_BUCKET}) can be streamed, not {bucket!r}")
        if ".." in prefix.split("/"):
            raise CorpusError("The S3 path may not contain '..'")
        return S3ShardStream(bucket, prefix, s3_client or _s3_client(), split)
    if spec.startswith("hf://"):
        ref, _, named_split = spec[len("hf://") :].partition(":")
        if not _HF_REF.match(ref) or ".." in ref:
            raise CorpusError(f"{ref!r} is not a Hugging Face dataset id (hf://owner/name[:split])")
        chosen = named_split or {"validation": "validation", "test": "test"}.get(split or "", "train")
        return HubStream(ref, chosen, datasets_module)
    return None


def take(stream: RecordStream, limit: int | None = None) -> list[dict[str, Any]]:
    """The first ``limit`` records (``DEFAULT_STREAM_LIMIT`` when None); stops reading there."""
    wanted = limit or DEFAULT_STREAM_LIMIT
    out: list[dict[str, Any]] = []
    for record in stream:
        out.append(record)
        if len(out) >= wanted:
            break
    return out
