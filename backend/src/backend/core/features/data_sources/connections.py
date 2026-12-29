"""Live status of storage connections: each listed connection is checked when the list is read.

- **s3**: ``HeadBucket`` (and a one-key listing under the prefix) with the S3 endpoint of the artifact store
  (``S3_ENDPOINT_URL``, ``S3_REGION``). Credentials come from the connection's secret (value
  ``ACCESS_KEY_ID:SECRET_ACCESS_KEY``, read through the secret store so the read is logged; the secret must allow the
  ``data_collection`` stage), or from the artifact store's own keys when the connection names no secret.
- **gcs**: the bucket is read (``gs://bucket/prefix``) with ``google-cloud-storage``; the secret holds a service
  account's JSON key, or none to use the server's default credentials.
- **azure**: the container is read (``az://container/prefix``) with ``azure-storage-blob``; the secret holds the
  account's connection string.
- **hf_bucket**: the bucket is read (``hf://buckets/<namespace>/<name>[/folder]``) with ``huggingface_hub``; the secret
  holds a Hugging Face access token. Without a secret the bucket is read anonymously, so only a public bucket works:
  the server's own Hugging Face token is never used for a project's connection.
- **local**: the folder exists and can be read (and written, for read-write connections).

Both SDKs are imported only when a check runs without an injected client; a missing one is reported as the
connection's error. Checks run in threads with short
timeouts, so a dead endpoint costs seconds, not minutes.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from backend.core.features.data_sources.models import StorageConnectionRow
from backend.core.features.data_sources.providers import BROWSABLE_STORAGE
from backend.core.platform.settings_catalog import display_path

logger = logging.getLogger(__name__)

SECRET_STAGE = "data_collection"
CONNECT_TIMEOUT_S, READ_TIMEOUT_S = 3, 5
ACCESS_NOTES = {"read_only": "read only", "read_write": "read and write"}

# (status, detail, status note)
Check = tuple[str, str | None, str | None]


def s3_location(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("An S3 connection's URI starts with s3://")
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    if not bucket:
        raise ValueError("The S3 URI names no bucket")
    return bucket, prefix


HF_BUCKET_SCHEME = "hf://buckets/"


def hf_bucket_location(uri: str) -> tuple[str, str]:
    """``("<namespace>/<name>", folder prefix)`` of ``hf://buckets/<namespace>/<name>[/folder]``."""
    if not uri.startswith(HF_BUCKET_SCHEME):
        raise ValueError(f"A Hugging Face bucket connection's URI starts with {HF_BUCKET_SCHEME}<namespace>/<name>")
    namespace, name, folder = [*uri[len(HF_BUCKET_SCHEME) :].split("/", 2), "", ""][:3]
    if not namespace or not name:
        raise ValueError(f"The bucket URI needs a namespace and a name: {HF_BUCKET_SCHEME}<namespace>/<name>")
    return f"{namespace}/{name}", folder.strip("/")


def location(provider_id: str, uri: str) -> tuple[str, str]:
    """``(bucket or container, prefix)`` of an S3, GCS, Azure or Hugging Face bucket URI; ValueError when it does not
    fit the provider."""
    if provider_id == "s3":
        return s3_location(uri)
    if provider_id == "hf_bucket":
        return hf_bucket_location(uri)
    schemes = {"gcs": ("gs://",), "azure": ("az://", "azure://")}[provider_id]
    scheme = next((x for x in schemes if uri.startswith(x)), None)
    if scheme is None:
        raise ValueError(f"A {provider_id.upper()} connection's URI starts with {schemes[0]}")
    bucket, _, prefix = uri[len(scheme) :].partition("/")
    if not bucket:
        raise ValueError(f"The {provider_id.upper()} URI names no bucket or container")
    return bucket, prefix


def s3_client(credentials: str | None) -> Any:
    import boto3
    from botocore.config import Config

    from backend.core.platform.config import settings

    key_id, secret = settings.S3_ACCESS_KEY_ID or None, settings.S3_SECRET_ACCESS_KEY or None
    if credentials is not None:
        key_id, sep, secret = credentials.partition(":")
        if not sep or not key_id or not secret:
            raise ValueError("The connection's secret must be ACCESS_KEY_ID:SECRET_ACCESS_KEY")
    return boto3.client(
        "s3",
        endpoint_url=settings.S3_ENDPOINT_URL or None,
        region_name=settings.S3_REGION,
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        config=Config(connect_timeout=CONNECT_TIMEOUT_S, read_timeout=READ_TIMEOUT_S, retries={"max_attempts": 1}),
    )


def check_s3(row: StorageConnectionRow, credentials: str | None, client: Any = None) -> Check:
    """Status of an S3 connection; ``client`` replaces the boto3 client (tests)."""
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        bucket, prefix = s3_location(row.uri)
        client = client or s3_client(credentials)
        client.head_bucket(Bucket=bucket)
        if prefix:
            client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
    except ValueError as exc:
        return "error", str(exc), None
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "error")
        return "error", f"S3 refused the check ({code})", None
    except BotoCoreError as exc:
        return "error", f"S3 cannot be reached: {exc}", None
    return "connected", None, ACCESS_NOTES.get(row.access)


def gcs_client(credentials: str | None) -> Any:
    """A ``google.cloud.storage.Client``: the secret's service-account JSON key, or the server's default credentials.
    ImportError when the SDK is not installed; ValueError when the secret is not JSON."""
    import json

    from google.cloud import storage

    if not credentials:
        return storage.Client()
    try:
        info = json.loads(credentials)
    except ValueError as exc:
        raise ValueError("A GCS connection's secret must hold a service account's JSON key") from exc
    return storage.Client.from_service_account_info(info)


def azure_service(credentials: str | None) -> Any:
    """A ``BlobServiceClient`` from the secret's connection string. ValueError without one; ImportError when the SDK is
    not installed."""
    if not credentials:
        raise ValueError("An Azure connection needs a secret holding the account's connection string")
    from azure.storage.blob import BlobServiceClient

    return BlobServiceClient.from_connection_string(credentials, connection_timeout=CONNECT_TIMEOUT_S)


def check_gcs(row: StorageConnectionRow, credentials: str | None, client: Any = None) -> Check:
    """Status of a GCS connection; ``client`` replaces the ``google.cloud.storage.Client`` (tests)."""
    try:
        bucket, prefix = location("gcs", row.uri)
        client = client or gcs_client(credentials)
        client.get_bucket(bucket)
        if prefix:
            next(iter(client.list_blobs(bucket, prefix=prefix, max_results=1)), None)
    except ValueError as exc:  # a bad URI, or a secret that is not JSON
        return "error", str(exc), None
    except ImportError:
        return "error", "The google-cloud-storage package is not installed on the server", None
    except Exception as exc:  # noqa: BLE001  # the SDK's errors are many; the check must report, not raise
        logger.warning("GCS check of %s failed: %s", row.uri, type(exc).__name__)
        return "error", f"GCS refused the check ({type(exc).__name__})", None
    return "connected", None, ACCESS_NOTES.get(row.access)


def check_azure(row: StorageConnectionRow, credentials: str | None, client: Any = None) -> Check:
    """Status of an Azure Blob connection; ``client`` replaces the ``BlobServiceClient`` (tests)."""
    try:
        container, prefix = location("azure", row.uri)
        client = client or azure_service(credentials)
        folder = client.get_container_client(container)
        folder.get_container_properties()
        if prefix:
            next(iter(folder.list_blobs(name_starts_with=prefix)), None)
    except ValueError as exc:
        return "error", str(exc), None
    except ImportError:
        return "error", "The azure-storage-blob package is not installed on the server", None
    except Exception as exc:  # noqa: BLE001  # the SDK's errors are many; the check must report, not raise
        logger.warning("Azure check of %s failed: %s", row.uri, type(exc).__name__)
        return "error", f"Azure refused the check ({type(exc).__name__})", None
    return "connected", None, ACCESS_NOTES.get(row.access)


def check_hf_bucket(row: StorageConnectionRow, credentials: str | None, api: Any = None) -> Check:
    """Status of a Hugging Face bucket connection; ``api`` replaces the ``HfApi`` (tests). No secret means an
    anonymous read (token ``False``): the server's own token is not lent to a project's connection."""
    import httpx
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    try:
        bucket_id, prefix = hf_bucket_location(row.uri)
        api = api or HfApi()
        token: str | bool = credentials or False
        api.bucket_info(bucket_id, token=token)
        if prefix:
            next(iter(api.list_bucket_tree(bucket_id, prefix=prefix, recursive=False, token=token)), None)
    except ValueError as exc:
        return "error", str(exc), None
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "error"
        if status in (401, 403, 404):
            return "error", f"Hugging Face cannot open the bucket ({status}): it is missing or private; a private bucket needs a secret holding a token", None
        return "error", f"Hugging Face refused the check ({status})", None
    except (httpx.HTTPError, OSError) as exc:
        return "error", f"Hugging Face cannot be reached: {type(exc).__name__}", None
    return "connected", None, ACCESS_NOTES.get(row.access)


def check_local(row: StorageConnectionRow) -> Check:
    folder = Path(row.uri).expanduser()
    if not folder.is_dir():
        return "error", "The folder does not exist on the server", None
    if not os.access(folder, os.R_OK | os.X_OK):
        return "error", "The server cannot read the folder", None
    if row.access == "read_write" and not os.access(folder, os.W_OK):
        return "error", "The server cannot write to the folder", None
    return "connected", None, "local folder"


def check(row: StorageConnectionRow, credentials: str | None) -> Check:
    """The live status of one connection (blocking: call in a thread)."""
    if row.provider_id == "s3":
        return check_s3(row, credentials)
    if row.provider_id == "gcs":
        return check_gcs(row, credentials)
    if row.provider_id == "azure":
        return check_azure(row, credentials)
    if row.provider_id == "hf_bucket":
        return check_hf_bucket(row, credentials)
    if row.provider_id == "local":
        return check_local(row)
    return "error", f"{row.provider_id} connections are not supported yet", None


def view(row: StorageConnectionRow, status: Check) -> dict[str, Any]:
    """``StorageConnection``."""
    state, detail, note = status
    return {
        "id": row.id,
        "provider_id": row.provider_id,
        "uri": row.uri,
        # What the screen shows: a local folder relative to the application root, anything else as it is.
        "display_uri": display_path(row.uri) if row.provider_id == "local" else row.uri,
        "access": row.access,
        "status": state,
        "detail": detail,
        "status_note": note,
        "secret_name": row.secret_name,
        "browsable": row.provider_id in BROWSABLE_STORAGE,
    }
