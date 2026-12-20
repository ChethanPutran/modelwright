"""Live status of storage connections: each listed connection is checked when the list is read.

- **s3**: ``HeadBucket`` (and a one-key listing under the prefix) with the S3 endpoint of the artifact store
  (``S3_ENDPOINT_URL``, ``S3_REGION``). Credentials come from the connection's secret (value
  ``ACCESS_KEY_ID:SECRET_ACCESS_KEY``, read through the secret store so the read is logged; the secret must allow the
  ``data_collection`` stage), or from the artifact store's own keys when the connection names no secret.
- **local**: the folder exists and can be read (and written, for read-write connections).

Other providers are not built: their connections report an error saying so. Checks run in threads with short
timeouts, so a dead endpoint costs seconds, not minutes.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from backend.core.features.data_sources.models import StorageConnectionRow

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


def _s3_client(credentials: str | None) -> Any:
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
        client = client or _s3_client(credentials)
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
        "access": row.access,
        "status": state,
        "detail": detail,
        "status_note": note,
        "secret_name": row.secret_name,
    }
