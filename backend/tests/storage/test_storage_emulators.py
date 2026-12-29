"""Browsing and reading S3, GCS and Azure connections through the real SDKs against local emulators (ISS-0466,
ISS-0467): SeaweedFS's S3 API, fake-gcs-server and Azurite. Each test runs only when its emulator's address is set,
so the suite passes without them; CI starts all three (``.github/workflows/backend.yml``). Locally:

    docker run -d --rm --name mw-emu-s3 -p 18333:8333 chrislusf/seaweedfs:4.58 server -s3 -dir=/data
    docker run -d --rm --name mw-emu-gcs -p 18444:4443 fsouza/fake-gcs-server -scheme http -port 4443
    docker run -d --rm --name mw-emu-azure -p 18000:10000 mcr.microsoft.com/azure-storage/azurite \
        azurite-blob --blobHost 0.0.0.0 --skipApiVersionCheck
    MW_S3_EMULATOR=http://127.0.0.1:18333 MW_GCS_EMULATOR=http://127.0.0.1:18444 \
        MW_AZURITE_BLOB=http://127.0.0.1:18000/devstoreaccount1 pytest tests/storage/test_storage_emulators.py

What an emulator cannot show (real sign-in, IAM refusals, provider limits) stays for a run against real accounts
(TODO.md, "Storage browsing is not yet checked against ...").
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from backend.core.features.data_sources.models import DataSourceError
from backend.core.features.data_sources.storage_browser import StorageSource, clean_path, make_source
from backend.core.platform.config import settings

# More files than one page holds, so the listing has to follow the provider's cursor.
PAGE = 5
TOP_FILES = 12
FILES = {
    **{f"root/file{i:02d}.txt": f"top {i}".encode() for i in range(TOP_FILES)},
    "root/cats/a.jpg": b"cat-a" * 100,
    "root/cats/b.jpg": b"cat-b",
    "root/cats/kittens/c.jpg": b"kitten",
    "root/dogs/d.jpg": b"dog",
    "outside/secret.txt": b"not under the connection's root",
}
# Azurite's published development account (not a secret: the same in every Azurite).
AZURITE_KEY = "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="


def _emulator(variable: str) -> str:
    value = os.environ.get(variable, "")
    if not value:
        pytest.skip(f"{variable} is not set (no emulator)")
    return value.rstrip("/")


def _bucket() -> str:
    return f"mw-{uuid.uuid4().hex[:12]}"


def _all_children(source: StorageSource, path: str) -> list[tuple[str, str, int | None]]:
    """Every child of ``path``, page by page, as (kind, path, size); each page lists its folders first."""
    out: list[tuple[str, str, int | None]] = []
    cursor: str | None = None
    pages = 0
    while True:
        entries, cursor = source.children(path, cursor, PAGE)
        kinds = [e.kind for e in entries]
        assert kinds == sorted(kinds, key=lambda k: k != "folder"), kinds
        out += [(e.kind, e.path, e.size) for e in entries]
        pages += 1
        if cursor is None:
            break
        assert pages < 20, "the cursor never ended"
    assert pages > 1, "the listing fitted one page; it should need the provider's cursor"
    return out


def _check(source: StorageSource, tmp_path: Path) -> None:
    root = _all_children(source, "")
    assert ("folder", "cats", None) in root and ("folder", "dogs", None) in root
    assert sorted(p for k, p, _ in root if k == "file") == [f"file{i:02d}.txt" for i in range(TOP_FILES)]
    assert all(size == len(FILES[f"root/{p}"]) for k, p, size in root if k == "file")
    assert not any("secret" in p or "outside" in p for _, p, _ in root)  # nothing above the root

    cats, cursor = source.children("cats", None, 100)
    assert cursor is None
    assert [(e.kind, e.path) for e in cats] == [
        ("folder", "cats/kittens"),
        ("file", "cats/a.jpg"),
        ("file", "cats/b.jpg"),
    ]

    assert sorted(source.walk("cats")) == [("cats/a.jpg", 500), ("cats/b.jpg", 5), ("cats/kittens/c.jpg", 6)]
    assert list(source.walk("dogs/d.jpg")) == [("dogs/d.jpg", 3)]

    seen: list[int] = []
    dest = tmp_path / "a.jpg"
    assert source.read("cats/a.jpg", dest, seen.append) == 500
    assert dest.read_bytes() == FILES["root/cats/a.jpg"] and sum(seen) == 500

    with pytest.raises(DataSourceError):
        clean_path("../outside/secret.txt")


def _seed(put: Callable[[str, bytes], None]) -> None:
    for key, data in FILES.items():
        put(key, data)


def test_s3_through_boto3_against_an_s3_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = _emulator("MW_S3_EMULATOR")
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", endpoint)
    # A connection's own keys, not the platform's (TODO: "a secret holding other keys than the platform's").
    monkeypatch.setattr(settings, "S3_ACCESS_KEY_ID", "")
    monkeypatch.setattr(settings, "S3_SECRET_ACCESS_KEY", "")
    bucket = _bucket()
    source = make_source("s3", f"s3://{bucket}/root", "connection-key:connection-secret")
    client = source.client  # type: ignore[attr-defined]
    client.create_bucket(Bucket=bucket)
    _seed(lambda key, data: client.put_object(Bucket=bucket, Key=key, Body=data))
    _check(source, tmp_path)


def test_gcs_through_the_google_sdk_against_fake_gcs_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("google.cloud.storage")
    # The SDK's own switch: requests go to the emulator, signed by no one.
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", _emulator("MW_GCS_EMULATOR"))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "modelwright-test")
    bucket = _bucket()
    source = make_source("gcs", f"gs://{bucket}/root")
    created = source.client.create_bucket(bucket)  # type: ignore[attr-defined]
    _seed(lambda key, data: created.blob(key).upload_from_string(data))
    _check(source, tmp_path)


def test_azure_through_the_blob_sdk_against_azurite(tmp_path: Path) -> None:
    pytest.importorskip("azure.storage.blob")
    endpoint = _emulator("MW_AZURITE_BLOB")
    connection_string = (
        f"DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey={AZURITE_KEY};BlobEndpoint={endpoint};"
    )
    container = _bucket()
    source = make_source("azure", f"az://{container}/root", connection_string)
    client = source.container  # type: ignore[attr-defined]
    client.create_container()
    _seed(lambda key, data: client.upload_blob(key, data))
    _check(source, tmp_path)
