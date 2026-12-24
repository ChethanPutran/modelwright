"""GCS and Azure artifact stores (ARTIFACT_STORE=gcs|azure): the same commit protocol as S3, against fake clients."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.core.platform.storage.artifact_store import (
    ArtifactStoreError,
    AzureArtifactStore,
    GcsArtifactStore,
    ObjectArtifactStore,
)


class _Blob:
    def __init__(self, objects: dict[str, bytes], key: str) -> None:
        self.objects, self.key, self.name = objects, key, key

    def exists(self) -> bool:
        return self.key in self.objects

    def upload_from_filename(self, path: str) -> None:
        self.objects[self.key] = Path(path).read_bytes()

    def upload_from_string(self, body: bytes, content_type: str = "") -> None:
        self.objects[self.key] = body

    def download_as_bytes(self) -> bytes:
        return self.objects[self.key]

    def download_to_filename(self, path: str) -> None:
        Path(path).write_bytes(self.objects[self.key])

    def delete(self) -> None:
        del self.objects[self.key]


class FakeGcs:
    def __init__(self, buckets: tuple[str, ...] = ("b",)) -> None:
        self.data: dict[str, dict[str, bytes]] = {name: {} for name in buckets}

    def bucket(self, name: str) -> Any:
        objects = self.data.get(name)
        outer = self

        class Bucket:
            def exists(self) -> bool:
                return objects is not None

            def blob(self, key: str) -> _Blob:
                return _Blob(outer.data[name], key)

        return Bucket()

    def list_blobs(self, name: str, prefix: str = "") -> list[_Blob]:
        return [_Blob(self.data[name], k) for k in list(self.data[name]) if k.startswith(prefix)]


def _tree(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("alpha")
    (folder / "sub" / "b.txt").write_text("beta")
    return folder


def test_gcs_round_trip_and_probe_cleanup(tmp_path: Path) -> None:
    client = FakeGcs()
    store = GcsArtifactStore(client, "b", tmp_path / "cache")
    uri = store.put(_tree(tmp_path), "runs/e1/n1/out")
    assert uri == "gs://b/runs/e1/n1/out"
    assert "runs/e1/n1/out/MANIFEST.json" in client.data["b"]
    local = store.open_local(uri)
    assert (local / "a.txt").read_text() == "alpha" and (local / "sub" / "b.txt").read_text() == "beta"
    store.remove("runs/e1")
    assert client.data["b"] == {}


def test_gcs_missing_bucket_is_a_readable_error(tmp_path: Path) -> None:
    store = GcsArtifactStore(FakeGcs(buckets=()), "b", tmp_path / "cache")
    with pytest.raises(ArtifactStoreError, match="does not exist"):
        store.put(_tree(tmp_path), "p/x")


def test_gcs_artifact_without_manifest_is_never_read(tmp_path: Path) -> None:
    store = GcsArtifactStore(FakeGcs(), "b", tmp_path / "cache")
    with pytest.raises(ArtifactStoreError, match=r"MANIFEST\.json"):
        store.open_local("gs://b/runs/e1/unfinished")


def test_gcs_download_is_checked_against_the_manifest(tmp_path: Path) -> None:
    client = FakeGcs()
    store = GcsArtifactStore(client, "b", tmp_path / "cache")
    uri = store.put(_tree(tmp_path), "p/x")
    client.data["b"]["p/x/a.txt"] = b"tampered"
    with pytest.raises(ArtifactStoreError, match="checksum"):
        store.open_local(uri)


def test_wrong_scheme_is_refused(tmp_path: Path) -> None:
    store: ObjectArtifactStore = GcsArtifactStore(FakeGcs(), "b", tmp_path / "cache")
    with pytest.raises(ArtifactStoreError, match="gs://"):
        store.open_local("s3://b/p/x")


def test_azure_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("azure.core")
    from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

    blobs: dict[str, bytes] = {}

    class Downloader:
        def __init__(self, key: str) -> None:
            self.key = key

        def readall(self) -> bytes:
            if self.key not in blobs:
                raise ResourceNotFoundError("missing")
            return blobs[self.key]

    class BlobClient:
        def __init__(self, key: str) -> None:
            self.key = key

        def upload_blob(self, body: Any, overwrite: bool = False) -> None:
            blobs[self.key] = body if isinstance(body, bytes) else body.read()

        def download_blob(self) -> Downloader:
            return Downloader(self.key)

    class ContainerClient:
        def list_blobs(self, name_starts_with: str = "") -> list[Any]:
            return [type("B", (), {"name": k}) for k in blobs if k.startswith(name_starts_with)]

        def delete_blob(self, name: str) -> None:
            del blobs[name]

    class Service:
        created = 0

        def create_container(self, name: str) -> None:
            if self.created:
                raise ResourceExistsError("exists")
            self.created += 1

        def get_blob_client(self, container: str, blob: str) -> BlobClient:
            return BlobClient(blob)

        def get_container_client(self, name: str) -> ContainerClient:
            return ContainerClient()

    store = AzureArtifactStore(Service(), "c", tmp_path / "cache")
    uri = store.put(_tree(tmp_path), "runs/e1/n1/out")
    assert uri == "az://c/runs/e1/n1/out"
    local = store.open_local(uri)
    assert (local / "sub" / "b.txt").read_text() == "beta"
    store.remove("runs")
    assert blobs == {}
    with pytest.raises(ArtifactStoreError, match=r"MANIFEST\.json"):
        store.open_local("az://c/runs/never")
