"""Artifact store (d16 §4, §8 step 3): step outputs in object storage (S3-compatible such as MinIO or AWS S3, Google
Cloud Storage, Azure Blob Storage).

With ``ARTIFACT_STORE=local`` (the default) nothing is copied: steps pass file paths under ``RUNTIME_PATH`` as before,
which works when every worker shares that folder. With ``s3``, ``gcs`` or ``azure`` each finished step's outputs are also
uploaded under ``runs/<execution>/<node>/<output>/``, and a worker that lacks an input's files downloads them into
``RUNTIME_PATH/cache/artifacts`` before the step runs.

Commit protocol: the files are uploaded first and ``MANIFEST.json`` (each file's relative path, size and sha256) last.
An artifact without a manifest is incomplete and is never read; downloads are checked against the manifest.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

logger = logging.getLogger(__name__)

MANIFEST = "MANIFEST.json"
CHUNK = 1024 * 1024


class ArtifactStoreError(RuntimeError):
    """An artifact could not be stored or read (missing, incomplete or corrupt)."""


class ArtifactStore(Protocol):
    def put(self, local: Path, prefix: str) -> str:
        """Upload a file or folder under ``prefix`` and commit it; returns its URI."""
        ...

    def open_local(self, uri: str) -> Path:
        """A local path with the artifact's content (downloaded once, then cached)."""
        ...


class LocalArtifactStore:
    """Files stay where the step wrote them; nothing to upload or download."""

    def put(self, local: Path, prefix: str) -> str:
        return str(local)

    def open_local(self, uri: str) -> Path:
        return Path(uri)


@dataclass
class S3Location:
    bucket: str
    prefix: str
    SCHEME = "s3"

    @classmethod
    def parse(cls, uri: str) -> S3Location:
        scheme = f"{cls.SCHEME}://"
        if not uri.startswith(scheme):
            raise ArtifactStoreError(f"Not an {scheme} URI: {uri}")
        bucket, _, prefix = uri.removeprefix(scheme).partition("/")
        if not bucket or not prefix:
            raise ArtifactStoreError(f"An artifact URI needs a bucket and a prefix: {uri}")
        return cls(bucket, prefix.rstrip("/"))


class GcsLocation(S3Location):
    SCHEME = "gs"


class AzureLocation(S3Location):
    SCHEME = "az"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _files(local: Path) -> Iterator[tuple[Path, str]]:
    if local.is_file():
        yield local, local.name
        return
    for path in sorted(local.rglob("*")):
        if path.is_file() and not path.is_symlink():
            yield path, path.relative_to(local).as_posix()


def _safe_relative(name: str) -> str:
    """A manifest entry must stay inside the artifact folder (the bucket is not trusted to be well-formed)."""
    rel = PurePosixPath(name)
    if not name or rel.is_absolute() or ".." in rel.parts or "\\" in name:
        raise ArtifactStoreError(f"Unsafe file name in artifact manifest: {name!r}")
    return rel.as_posix()


class MissingObjectError(Exception):
    """A backend's way to say the object does not exist (each SDK has its own exception)."""


class ObjectArtifactStore:
    """Artifacts in a bucket or container. A subclass supplies five calls; the commit protocol, the manifest and the
    local cache are shared, so every cloud behaves the same."""

    scheme: str = ""
    location: type[S3Location] = S3Location

    def __init__(self, container: str, cache_dir: Path) -> None:
        self.container = container
        self.cache_dir = cache_dir
        self._container_checked = False

    # -- the calls a backend implements ---------------------------------------------------------------------------
    def _ensure_container(self) -> None:
        raise NotImplementedError

    def _upload_file(self, path: Path, key: str) -> None:
        raise NotImplementedError

    def _put_bytes(self, key: str, body: bytes) -> None:
        raise NotImplementedError

    def _read_bytes(self, container: str, key: str) -> bytes:
        """The object's bytes; ``MissingObjectError`` when there is none."""
        raise NotImplementedError

    def _download_file(self, container: str, key: str, dest: Path) -> None:
        raise NotImplementedError

    def _delete_prefix(self, prefix: str) -> None:
        raise NotImplementedError

    # -- shared ---------------------------------------------------------------------------------------------------
    def remove(self, prefix: str) -> None:
        """Delete every object under ``prefix`` (the reachability probe cleans up after itself)."""
        self._delete_prefix(prefix.strip("/"))

    def put(self, local: Path, prefix: str) -> str:
        if not local.exists():
            raise ArtifactStoreError(f"Nothing to upload at {local}")
        if not self._container_checked:
            self._ensure_container()
            self._container_checked = True
        prefix = prefix.strip("/")
        entries = []
        for path, rel in _files(local):
            self._upload_file(path, f"{prefix}/{rel}")
            entries.append({"path": rel, "size": path.stat().st_size, "sha256": _sha256(path)})
        manifest = {
            "kind": "file" if local.is_file() else "dir",
            "files": entries,
            "created_at": datetime.now(UTC).isoformat(),
        }
        self._put_bytes(f"{prefix}/{MANIFEST}", json.dumps(manifest).encode())
        uri = f"{self.scheme}://{self.container}/{prefix}"
        logger.info("Stored %d file(s) from %s as %s", len(entries), local, uri)
        return uri

    def _manifest(self, loc: S3Location) -> dict[str, Any]:
        where = f"{self.scheme}://{loc.bucket}/{loc.prefix}"
        try:
            body = self._read_bytes(loc.bucket, f"{loc.prefix}/{MANIFEST}")
        except MissingObjectError as exc:
            raise ArtifactStoreError(
                f"{where} has no {MANIFEST}: the upload did not finish or it was deleted"
            ) from exc
        manifest = json.loads(body)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
            raise ArtifactStoreError(f"{where}/{MANIFEST} is not a valid manifest")
        return manifest

    def open_local(self, uri: str) -> Path:
        loc = self.location.parse(uri)
        target = self.cache_dir / hashlib.sha256(uri.encode()).hexdigest()[:24]
        done = target / ".complete"
        if done.exists():
            return self._entry(target, json.loads(done.read_text()))
        manifest = self._manifest(loc)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="download-", dir=self.cache_dir))
        try:
            content = staging / "content"
            for entry in manifest["files"]:
                rel = _safe_relative(str(entry.get("path", "")))
                dest = content / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                self._download_file(loc.bucket, f"{loc.prefix}/{rel}", dest)
                if _sha256(dest) != entry.get("sha256"):
                    raise ArtifactStoreError(f"{uri}/{rel} does not match its manifest checksum")
            (staging / ".complete").write_text(json.dumps(manifest))
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        logger.info("Downloaded %s to %s", uri, target)
        return self._entry(target, manifest)

    @staticmethod
    def _entry(target: Path, manifest: dict[str, Any]) -> Path:
        content = target / "content"
        files = manifest.get("files") or []
        if manifest.get("kind") == "file" and len(files) == 1:
            return content / _safe_relative(str(files[0]["path"]))
        return content


class S3ArtifactStore(ObjectArtifactStore):
    """S3 API (MinIO, AWS S3, Ceph RGW, R2). ``client`` is a boto3 S3 client; tests pass a fake."""

    scheme = "s3"
    location = S3Location

    def __init__(self, client: Any, bucket: str, cache_dir: Path) -> None:
        super().__init__(bucket, cache_dir)
        self.client = client
        self.bucket = bucket

    def _ensure_container(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            logger.info("Creating artifact bucket %s", self.bucket)
            self.client.create_bucket(Bucket=self.bucket)

    def _upload_file(self, path: Path, key: str) -> None:
        self.client.upload_file(str(path), self.bucket, key)

    def _put_bytes(self, key: str, body: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType="application/json")

    def _read_bytes(self, container: str, key: str) -> bytes:
        from botocore.exceptions import ClientError

        try:
            return bytes(self.client.get_object(Bucket=container, Key=key)["Body"].read())
        except ClientError as exc:
            raise MissingObjectError(key) from exc

    def _download_file(self, container: str, key: str, dest: Path) -> None:
        self.client.download_file(container, key, str(dest))

    def _delete_prefix(self, prefix: str) -> None:
        listed = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        for item in listed.get("Contents", []):
            self.client.delete_object(Bucket=self.bucket, Key=item["Key"])


class GcsArtifactStore(ObjectArtifactStore):
    """Google Cloud Storage. ``client`` is a ``google.cloud.storage.Client``; tests pass a fake."""

    scheme = "gs"
    location = GcsLocation

    def __init__(self, client: Any, bucket: str, cache_dir: Path) -> None:
        super().__init__(bucket, cache_dir)
        self.client = client

    def _ensure_container(self) -> None:
        # A bucket is created by the operator (it needs a project, a location and a class); only check it is there.
        if not self.client.bucket(self.container).exists():
            raise ArtifactStoreError(
                f"The GCS bucket {self.container!r} does not exist or is not visible to these credentials"
            )

    def _upload_file(self, path: Path, key: str) -> None:
        self.client.bucket(self.container).blob(key).upload_from_filename(str(path))

    def _put_bytes(self, key: str, body: bytes) -> None:
        self.client.bucket(self.container).blob(key).upload_from_string(body, content_type="application/json")

    def _read_bytes(self, container: str, key: str) -> bytes:
        blob = self.client.bucket(container).blob(key)
        if not blob.exists():
            raise MissingObjectError(key)
        return bytes(blob.download_as_bytes())

    def _download_file(self, container: str, key: str, dest: Path) -> None:
        self.client.bucket(container).blob(key).download_to_filename(str(dest))

    def _delete_prefix(self, prefix: str) -> None:
        for blob in self.client.list_blobs(self.container, prefix=prefix):
            blob.delete()


class AzureArtifactStore(ObjectArtifactStore):
    """Azure Blob Storage. ``service`` is an ``azure.storage.blob.BlobServiceClient``; tests pass a fake."""

    scheme = "az"
    location = AzureLocation

    def __init__(self, service: Any, container: str, cache_dir: Path) -> None:
        super().__init__(container, cache_dir)
        self.service = service

    def _blob(self, container: str, key: str) -> Any:
        return self.service.get_blob_client(container=container, blob=key)

    def _ensure_container(self) -> None:
        from azure.core.exceptions import ResourceExistsError

        try:
            self.service.create_container(self.container)
        except ResourceExistsError:
            pass

    def _upload_file(self, path: Path, key: str) -> None:
        with path.open("rb") as f:
            self._blob(self.container, key).upload_blob(f, overwrite=True)

    def _put_bytes(self, key: str, body: bytes) -> None:
        self._blob(self.container, key).upload_blob(body, overwrite=True)

    def _read_bytes(self, container: str, key: str) -> bytes:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return bytes(self._blob(container, key).download_blob().readall())
        except ResourceNotFoundError as exc:
            raise MissingObjectError(key) from exc

    def _download_file(self, container: str, key: str, dest: Path) -> None:
        dest.write_bytes(self._blob(container, key).download_blob().readall())

    def _delete_prefix(self, prefix: str) -> None:
        container = self.service.get_container_client(self.container)
        for blob in container.list_blobs(name_starts_with=prefix):
            container.delete_blob(blob.name)


def _missing_sdk(package: str, store: str) -> ArtifactStoreError:
    return ArtifactStoreError(
        f"ARTIFACT_STORE={store} needs the {package} package: run `uv sync --extra cloud-storage` (keep your other extras)"
    )


def _gcs_client(settings: Any) -> Any:
    try:
        from google.cloud import storage
    except ImportError as exc:
        raise _missing_sdk("google-cloud-storage", "gcs") from exc
    if settings.GCS_SERVICE_ACCOUNT_FILE:
        return storage.Client.from_service_account_json(settings.GCS_SERVICE_ACCOUNT_FILE)
    return storage.Client()  # Application Default Credentials


def _azure_service(settings: Any) -> Any:
    try:
        from azure.storage.blob import BlobServiceClient
    except ImportError as exc:
        raise _missing_sdk("azure-storage-blob", "azure") from exc
    if settings.AZURE_STORAGE_CONNECTION_STRING:
        return BlobServiceClient.from_connection_string(settings.AZURE_STORAGE_CONNECTION_STRING)
    if settings.AZURE_STORAGE_ACCOUNT_URL:
        from azure.identity import DefaultAzureCredential

        return BlobServiceClient(settings.AZURE_STORAGE_ACCOUNT_URL, credential=DefaultAzureCredential())
    raise ArtifactStoreError("ARTIFACT_STORE=azure needs AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT_URL")


_STORE: ArtifactStore | None = None


def get_artifact_store() -> ArtifactStore:
    """The configured store (one per process)."""
    global _STORE
    if _STORE is None:
        from backend.core.platform.config import settings

        if settings.ARTIFACT_STORE == "s3":
            import boto3

            client = boto3.client(
                "s3",
                endpoint_url=settings.S3_ENDPOINT_URL or None,
                region_name=settings.S3_REGION,
                aws_access_key_id=settings.S3_ACCESS_KEY_ID or None,
                aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY or None,
            )
            _STORE = S3ArtifactStore(client, settings.S3_BUCKET, Path(settings.RUNTIME_PATH) / "cache" / "artifacts")
        elif settings.ARTIFACT_STORE == "gcs":
            cache = Path(settings.RUNTIME_PATH) / "cache" / "artifacts"
            _STORE = GcsArtifactStore(_gcs_client(settings), settings.GCS_BUCKET, cache)
        elif settings.ARTIFACT_STORE == "azure":
            cache = Path(settings.RUNTIME_PATH) / "cache" / "artifacts"
            _STORE = AzureArtifactStore(_azure_service(settings), settings.AZURE_STORAGE_CONTAINER, cache)
        elif settings.ARTIFACT_STORE == "local":
            _STORE = LocalArtifactStore()
        else:  # a store an enabled plugin adds (D27 §5)
            from backend.core.platform.backends import UnknownBackendError, storage_backend

            try:
                _STORE = storage_backend(settings.ARTIFACT_STORE).make(settings)
            except UnknownBackendError as exc:
                raise ArtifactStoreError(str(exc)) from exc
    return _STORE


def reset_artifact_store() -> None:
    """Forget the cached store (tests, settings changes)."""
    global _STORE
    _STORE = None
