"""What a storage connection may be (ISS-0245): the provider must be a built storage kind, the URI must fit it, a
local folder must lie where steps may read, and credentials are only ever named by secret (never held here)."""

from __future__ import annotations

from pathlib import Path

from backend.core.features.data_sources import connections, providers
from backend.core.features.data_sources.models import DataSourceError
from backend.core.features.data_sources.store import ACCESS


def check_provider(provider_id: str) -> None:
    found = next((p for p in providers.PROVIDERS if p["id"] == provider_id and p["kind"] == "storage"), None)
    if found is None:
        raise DataSourceError(f"{provider_id!r} is not a storage provider; see GET /data-sources/providers")
    if found["status"] != "available" or provider_id not in providers.CHECKED_STORAGE:
        raise DataSourceError(f"{found['name']} connections are not built yet")


def check_access(access: str) -> None:
    if access not in ACCESS:
        raise DataSourceError(f"Access is one of {', '.join(ACCESS)}")


def check_uri(provider_id: str, uri: str) -> str:
    """The cleaned URI; DataSourceError when it does not fit the provider."""
    uri = uri.strip()
    if provider_id in ("s3", "gcs", "azure", "hf_bucket"):
        try:
            connections.location(provider_id, uri)
        except ValueError as exc:
            raise DataSourceError(str(exc)) from exc
        return uri.rstrip("/")
    if not Path(uri).expanduser().is_absolute():
        raise DataSourceError("A local connection needs an absolute folder path")
    from backend.core.pipeline.engine.artifact_resolver import ArtifactResolutionError, check_input_path

    try:
        check_input_path(uri, "uri")
    except ArtifactResolutionError as exc:
        raise DataSourceError(str(exc)) from exc
    return uri


def check_secret_use(provider_id: str, secret_name: str | None) -> None:
    if secret_name and provider_id not in providers.SECRET_STORAGE:
        raise DataSourceError(
            "Only an S3, GCS, Azure or Hugging Face bucket connection takes a secret (S3: ACCESS_KEY_ID:SECRET_ACCESS_KEY, "
            "GCS: service account JSON, Azure: connection string, Hugging Face: an access token)"
        )
