"""The reachability check (D23 §6.5): Redis, its exposure, the artifact store round trip and shared data."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.core.pipeline.compute import reachability
from backend.core.platform.storage.artifact_store import LocalArtifactStore, S3ArtifactStore


class _Redis:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def ping(self) -> bool:
        if self.fail:
            raise ConnectionError("refused")
        return True


class _S3:
    """The boto3 calls S3ArtifactStore and the probe clean-up make."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def head_bucket(self, Bucket: str) -> None:
        return None

    def put_object(self, Bucket: str, Key: str, Body: Any, **_: Any) -> None:
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.read()

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        self.objects[Key] = Path(Filename).read_bytes()

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        import io

        return {"Body": io.BytesIO(self.objects[Key])}

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        Path(Filename).write_bytes(self.objects[Key])

    def list_objects_v2(self, Bucket: str, Prefix: str) -> dict[str, Any]:
        return {"Contents": [{"Key": key} for key in self.objects if key.startswith(Prefix)]}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop(Key, None)


def test_redis_that_answers_passes_and_one_that_does_not_fails() -> None:
    ok = asyncio.run(reachability.check_redis("redis://127.0.0.1:6379/0", redis=_Redis()))
    assert [(c.name, c.ok) for c in ok] == [("redis", True)]
    bad = asyncio.run(reachability.check_redis("redis://127.0.0.1:6379/0", redis=_Redis(fail=True)))
    assert bad[0].name == "redis" and not bad[0].ok and "refused" in bad[0].detail


def test_a_public_redis_address_is_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reachability, "_public_addresses", lambda host: ["8.8.8.8"])
    checks = asyncio.run(reachability.check_redis("redis://redis.example.com:6379/0", redis=_Redis()))
    exposure = checks[-1]
    assert exposure.name == "redis_exposure" and exposure.warning and "8.8.8.8" in exposure.detail


def test_private_addresses_are_not_public() -> None:
    assert reachability._public_addresses("127.0.0.1") == []
    assert reachability._public_addresses("10.0.0.5") == []


def test_the_artifact_store_round_trip(tmp_path: Path) -> None:
    local = reachability.check_artifact_store(LocalArtifactStore(), tmp_path)
    assert local.ok and "local" in local.detail
    client = _S3()
    s3 = reachability.check_artifact_store(S3ArtifactStore(client, "bucket", tmp_path / "cache"), tmp_path)
    assert s3.ok, s3.detail
    assert not any(key.startswith(reachability.PROBE_PREFIX) for key in client.objects)


def test_an_artifact_store_that_fails_is_reported(tmp_path: Path) -> None:
    class Broken(LocalArtifactStore):
        def put(self, local: Path, prefix: str) -> str:
            raise OSError("read-only file system")

    check = reachability.check_artifact_store(Broken(), tmp_path)
    assert not check.ok and "read-only" in check.detail


def test_remote_nodes_need_the_s3_store() -> None:
    assert reachability.check_shared_data("local", []).ok
    assert all(reachability.check_shared_data(kind, ["box"]).ok for kind in ("s3", "gcs", "azure"))
    refused = reachability.check_shared_data("local", ["box"])
    assert not refused.ok and refused.warning and "ARTIFACT_STORE to s3, gcs or azure" in refused.detail
