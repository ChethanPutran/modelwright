"""The kinds of credential a secret can hold (cloud storage, cloud deployment, Hugging Face) and how to check one.

The Secrets screen offers these as a "Type" list so the user sees the format to paste and is told about a malformed
value when adding it, not later when a bucket connection or deployment fails. A kind is only a hint and a check: the
store keeps the value as an opaque string and does not remember the kind.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass


class SecretFormatError(ValueError):
    """The value does not have the format its kind expects (the message says what is wrong, never echoing the value)."""


def _json_object(value: str, required: tuple[str, ...]) -> dict[str, object]:
    try:
        data = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SecretFormatError("Expected a JSON object; the value is not valid JSON") from exc
    if not isinstance(data, dict):
        raise SecretFormatError("Expected a JSON object")
    missing = [key for key in required if not data.get(key)]
    if missing:
        raise SecretFormatError(f"The JSON is missing: {', '.join(missing)}")
    return data


def _key_pair(value: str) -> None:
    key_id, _, secret = value.partition(":")
    if not key_id or not secret or any(ch.isspace() for ch in value):
        raise SecretFormatError("Expected ACCESS_KEY_ID:SECRET_ACCESS_KEY with no spaces")


def _aws_json(value: str) -> None:
    _json_object(value, ("aws_access_key_id", "aws_secret_access_key"))


def _gcp_service_account(value: str) -> None:
    data = _json_object(value, ("type", "client_email", "private_key"))
    if data["type"] != "service_account":
        raise SecretFormatError('Expected a service-account key: "type" must be "service_account"')


def _azure_connection_string(value: str) -> None:
    parts = dict(item.split("=", 1) for item in value.strip().split(";") if "=" in item)
    if "AccountName" not in parts or not ({"AccountKey", "SharedAccessSignature"} & parts.keys()):
        raise SecretFormatError("Expected a storage connection string with AccountName and AccountKey (or a SAS)")


def _azure_principal(value: str) -> None:
    _json_object(value, ("tenant_id", "client_id", "client_secret"))


def _hf_token(value: str) -> None:
    if not value.startswith("hf_") or any(ch.isspace() for ch in value):
        raise SecretFormatError('A Hugging Face access token starts with "hf_" and has no spaces')


@dataclass(frozen=True)
class SecretKind:
    id: str
    label: str
    provider: str
    used_for: str
    format_hint: str
    placeholder: str
    suggested_name: str
    check: Callable[[str], None]


SECRET_KINDS: tuple[SecretKind, ...] = (
    SecretKind(
        "aws_access_keys",
        "AWS access keys",
        "aws",
        "Amazon S3 storage connection",
        "ACCESS_KEY_ID:SECRET_ACCESS_KEY",
        "AKIA...:wJalr...",
        "AWS_S3_KEYS",
        _key_pair,
    ),
    SecretKind(
        "aws_sagemaker_json",
        "AWS credentials (JSON)",
        "aws",
        "SageMaker deployment",
        'JSON {"aws_access_key_id", "aws_secret_access_key"[, "aws_session_token"]}',
        '{"aws_access_key_id": "...", "aws_secret_access_key": "..."}',
        "AWS_DEPLOY_KEYS",
        _aws_json,
    ),
    SecretKind(
        "gcp_service_account",
        "Google Cloud service account",
        "gcp",
        "Cloud Storage connection, Vertex AI deployment",
        "The service-account key file, pasted whole (JSON)",
        '{"type": "service_account", ...}',
        "GCS_SA_KEY",
        _gcp_service_account,
    ),
    SecretKind(
        "azure_connection_string",
        "Azure storage connection string",
        "azure",
        "Azure Blob Storage connection",
        "DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net",
        "DefaultEndpointsProtocol=https;AccountName=...",
        "AZURE_BLOB_CONN",
        _azure_connection_string,
    ),
    SecretKind(
        "azure_service_principal",
        "Azure service principal",
        "azure",
        "Azure ML deployment",
        'JSON {"tenant_id", "client_id", "client_secret"}',
        '{"tenant_id": "...", "client_id": "...", "client_secret": "..."}',
        "AZURE_ML_SP",
        _azure_principal,
    ),
    SecretKind(
        "huggingface_token",
        "Hugging Face access token",
        "huggingface",
        "Hub imports, buckets, Inference Endpoints",
        "A token starting with hf_",
        "hf_...",
        "HF_TOKEN",
        _hf_token,
    ),
)

_BY_ID = {kind.id: kind for kind in SECRET_KINDS}


def validate_secret_value(kind_id: str, value: str) -> None:
    """Raise ``SecretFormatError`` when ``value`` is not a ``kind_id`` credential (or the kind is unknown)."""
    kind = _BY_ID.get(kind_id)
    if kind is None:
        raise SecretFormatError(f"Unknown secret type '{kind_id}'; choose one from GET /secrets/types")
    kind.check(value)
