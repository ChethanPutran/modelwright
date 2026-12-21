"""Browsing and reading a storage connection: the folders and files under its root, for the Browse screen and for
importing a selection as a dataset (S3 and local-folder connections; GCS and Azure connections are checked but not
browsed yet).

A ``StorageSource`` works on paths relative to the connection's root (``s3://bucket/prefix`` or an absolute folder).
Every path a caller sends passes ``clean_path`` first: no ``..``, no empty or absolute segments, so a request cannot
leave the root. The calls block; run them in a thread. Credentials come from the connection's secret and are handed in
by the service, never kept here.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from backend.core.features.data_sources import connections
from backend.core.features.data_sources.models import DataSourceError, ProviderUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_PAGE, MAX_PAGE = 100, 500
CHUNK_BYTES = 1 << 20
MAX_PATH_CHARS = 1024
NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}

# Called with the bytes read so far in the current file's chunk; it raises to stop (size cap, job stopped).
Chunk = Callable[[int], None]


@dataclass(frozen=True)
class Entry:
    name: str
    path: str  # relative to the connection's root, '/'-separated
    kind: str  # "folder" or "file"
    size: int | None = None
    modified: datetime | None = None


class StorageSource(Protocol):
    """What browsing and importing need of a connection."""

    def children(self, path: str, cursor: str | None, limit: int) -> tuple[list[Entry], str | None]:
        """One page of the folder's children (folders first on each page) and the cursor of the next page."""
        ...

    def walk(self, path: str) -> Iterator[tuple[str, int]]:
        """The files at ``path`` (the file itself, or every file below the folder) as ``(relative path, bytes)``."""
        ...

    def read(self, path: str, dest: Path, on_chunk: Chunk) -> int:
        """Copy one file to ``dest`` chunk by chunk, calling ``on_chunk(len)``; returns the bytes written."""
        ...


def clean_path(path: str) -> str:
    """``path`` without surrounding slashes; DataSourceError when it could leave the connection's root."""
    if len(path) > MAX_PATH_CHARS:
        raise DataSourceError(f"A path is limited to {MAX_PATH_CHARS} characters")
    if "\\" in path or "\x00" in path:
        raise DataSourceError("A path uses '/' between folders and has no backslashes or null characters")
    parts = [p for p in path.strip("/").split("/")] if path.strip("/") else []
    if any(p in ("", ".", "..") for p in parts):
        raise DataSourceError("A path cannot hold empty, '.' or '..' parts")
    return "/".join(parts)


def _copy(chunks: Iterator[bytes], dest: Path, on_chunk: Chunk) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with dest.open("wb") as out:
        for chunk in chunks:
            on_chunk(len(chunk))
            out.write(chunk)
            written += len(chunk)
    return written


class S3Source:
    """A bucket (and optional prefix) read through an S3 client (boto3 or a test double)."""

    def __init__(self, client: Any, bucket: str, prefix: str) -> None:
        self.client, self.bucket = client, bucket
        self.root = prefix.strip("/") + "/" if prefix.strip("/") else ""

    def _key(self, path: str) -> str:
        return self.root + path

    def children(self, path: str, cursor: str | None, limit: int) -> tuple[list[Entry], str | None]:
        prefix = self._key(path + "/") if path else self.root
        args: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix, "Delimiter": "/", "MaxKeys": limit}
        if cursor:
            args["ContinuationToken"] = cursor
        page = self.client.list_objects_v2(**args)
        entries = [
            Entry(name=p["Prefix"][len(prefix) : -1], path=p["Prefix"][len(self.root) : -1], kind="folder")
            for p in page.get("CommonPrefixes", [])
        ]
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key == prefix or key.endswith("/"):  # the folder's own marker object
                continue
            entries.append(
                Entry(
                    name=key[len(prefix) :],
                    path=key[len(self.root) :],
                    kind="file",
                    size=int(obj["Size"]),
                    modified=obj.get("LastModified"),
                )
            )
        return entries, page.get("NextContinuationToken") if page.get("IsTruncated") else None

    def _is_file(self, path: str) -> int | None:
        """The size when ``path`` is an object, None when it is not (a folder or nothing)."""
        from botocore.exceptions import ClientError

        try:
            return int(self.client.head_object(Bucket=self.bucket, Key=self._key(path))["ContentLength"])
        except ClientError as exc:
            if str(exc.response.get("Error", {}).get("Code")) in NOT_FOUND_CODES:
                return None
            raise

    def walk(self, path: str) -> Iterator[tuple[str, int]]:
        if path and (size := self._is_file(path)) is not None:
            yield path, size
            return
        prefix = self._key(path + "/") if path else self.root
        token: str | None = None
        while True:
            args: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                args["ContinuationToken"] = token
            page = self.client.list_objects_v2(**args)
            for obj in page.get("Contents", []):
                if not obj["Key"].endswith("/"):
                    yield obj["Key"][len(self.root) :], int(obj["Size"])
            if not page.get("IsTruncated"):
                return
            token = page.get("NextContinuationToken")

    def read(self, path: str, dest: Path, on_chunk: Chunk) -> int:
        body = self.client.get_object(Bucket=self.bucket, Key=self._key(path))["Body"]
        try:
            return _copy(iter(lambda: body.read(CHUNK_BYTES), b""), dest, on_chunk)
        finally:
            body.close()


class LocalSource:
    """A folder on the machine the API runs on, kept inside its root (symlinks that point out are not followed)."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _resolve(self, path: str) -> Path:
        target = (self.root / path).resolve() if path else self.root
        if not target.is_relative_to(self.root):
            raise DataSourceError("That path is outside the connection's folder")
        return target

    def children(self, path: str, cursor: str | None, limit: int) -> tuple[list[Entry], str | None]:
        folder = self._resolve(path)
        if not folder.is_dir():
            raise DataSourceError(f"{path or '/'} is not a folder in this connection")
        offset = int(cursor) if cursor and cursor.isdigit() else 0
        children = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        entries: list[Entry] = []
        for child in children[offset : offset + limit]:
            rel = child.relative_to(self.root).as_posix()
            if child.is_dir():
                entries.append(Entry(name=child.name, path=rel, kind="folder"))
            elif child.is_file():
                stat = child.stat()
                entries.append(
                    Entry(
                        name=child.name,
                        path=rel,
                        kind="file",
                        size=stat.st_size,
                        modified=datetime.fromtimestamp(stat.st_mtime, UTC),
                    )
                )
        more = offset + limit
        return entries, str(more) if more < len(children) else None

    def walk(self, path: str) -> Iterator[tuple[str, int]]:
        target = self._resolve(path)
        if target.is_file():
            yield target.relative_to(self.root).as_posix(), target.stat().st_size
            return
        if not target.is_dir():
            raise DataSourceError(f"{path or '/'} does not exist in this connection")
        for folder, _dirs, files in os.walk(target):
            for name in sorted(files):
                file = (Path(folder) / name).resolve()
                if file.is_file() and file.is_relative_to(self.root):  # a link out of the root is skipped
                    yield file.relative_to(self.root).as_posix(), file.stat().st_size

    def read(self, path: str, dest: Path, on_chunk: Chunk) -> int:
        source = self._resolve(path)
        if not source.is_file():
            raise DataSourceError(f"{path} is not a file in this connection")
        with source.open("rb") as handle:
            return _copy(iter(lambda: handle.read(CHUNK_BYTES), b""), dest, on_chunk)


def make_source(provider_id: str, uri: str, credentials: str | None = None) -> StorageSource:
    """The source of a connection; ``credentials`` is its secret's value (S3: ``ACCESS_KEY_ID:SECRET_ACCESS_KEY``)."""
    if provider_id == "s3":
        bucket, prefix = connections.s3_location(uri)
        try:
            client = connections.s3_client(credentials)
        except ValueError as exc:
            raise DataSourceError(str(exc)) from exc
        return S3Source(client, bucket, prefix)
    if provider_id == "local":
        from backend.core.features.data_sources import connection_rules

        return LocalSource(Path(connection_rules.check_uri("local", uri)).expanduser())
    raise ProviderUnavailableError(
        f"Browsing a {provider_id} connection is not available yet; S3 and local folders are"
    )
