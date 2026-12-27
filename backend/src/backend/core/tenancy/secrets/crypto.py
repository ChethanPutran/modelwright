"""Envelope encryption of project secrets (d17 §8) with AES-256-GCM from ``cryptography``.

Each value is encrypted with its own random data key; the data key is encrypted with the platform's key-encryption
key. Both ciphertexts are bound to the secret's project and name (associated data), so a stored value cannot be
moved to another secret. The key-encryption key is ``SECRETS_KEY`` (url-safe base64 of 32 bytes); when that is empty,
a key file is created under ``RUNTIME_PATH/keys`` with owner-only permissions (laptop mode, d17 §8) and a warning is
logged, because a key next to the database protects only against leaks of the database alone. With ``ENVIRONMENT`` staging
or production no such file is created; one made earlier is still read, so its secrets stay usable.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from backend.core.platform.config import Environment, settings

logger = logging.getLogger(__name__)

KEY_BYTES = 32
NONCE_BYTES = 12
KEY_FILE_MODE = 0o600
KEY_ID_CHARS = 16


class SecretKeyError(RuntimeError):
    """The key-encryption key is missing, malformed, or not the one the value was sealed with."""


@dataclass(frozen=True)
class Sealed:
    """A stored secret value: the encrypted value, its encrypted data key, and which platform key sealed it."""

    value: str
    data_key: str
    key_id: str


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text.encode())


def key_file() -> Path:
    return settings.RUNTIME_PATH / "keys" / "secrets.key"


def _load_or_create_key_file() -> bytes:
    path = key_file()
    if not path.exists():
        if settings.ENVIRONMENT != Environment.DEVELOPMENT:
            raise SecretKeyError(f"Set SECRETS_KEY (url-safe base64 of 32 random bytes): ENVIRONMENT is {settings.ENVIRONMENT}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, KEY_FILE_MODE)
        with os.fdopen(fd, "w") as handle:
            handle.write(_b64(secrets.token_bytes(KEY_BYTES)))
        logger.warning(
            "SECRETS_KEY is empty: created a key file at %s. Set SECRETS_KEY (outside the data folder) in production.",
            path,
        )
    return path.read_text().strip().encode()


def master_key() -> bytes:
    """The key-encryption key: ``SECRETS_KEY`` or the local key file."""
    raw = settings.SECRETS_KEY.encode() if settings.SECRETS_KEY else _load_or_create_key_file()
    try:
        key = base64.urlsafe_b64decode(raw)
    except (binascii.Error, ValueError) as exc:
        raise SecretKeyError("SECRETS_KEY must be url-safe base64 of 32 random bytes") from exc
    if len(key) != KEY_BYTES:
        raise SecretKeyError("SECRETS_KEY must be url-safe base64 of 32 random bytes")
    return key


def key_id(key: bytes) -> str:
    """A fingerprint that names the key without revealing it (to tell which key sealed a value)."""
    return hashlib.sha256(key).hexdigest()[:KEY_ID_CHARS]


def _aad(project_id: str, name: str) -> bytes:
    return f"{project_id}\x00{name}".encode()


def seal(project_id: str, name: str, value: str) -> Sealed:
    key = master_key()
    data_key = AESGCM.generate_key(bit_length=KEY_BYTES * 8)
    aad = _aad(project_id, name)
    value_nonce, key_nonce = os.urandom(NONCE_BYTES), os.urandom(NONCE_BYTES)
    sealed_value = value_nonce + AESGCM(data_key).encrypt(value_nonce, value.encode(), aad)
    sealed_key = key_nonce + AESGCM(key).encrypt(key_nonce, data_key, aad)
    return Sealed(value=_b64(sealed_value), data_key=_b64(sealed_key), key_id=key_id(key))


def unseal(project_id: str, name: str, sealed: Sealed) -> str:
    key = master_key()
    if sealed.key_id != key_id(key):
        raise SecretKeyError(f"Secret {name} was sealed with another platform key ({sealed.key_id})")
    aad = _aad(project_id, name)
    try:
        raw_key = _unb64(sealed.data_key)
        data_key = AESGCM(key).decrypt(raw_key[:NONCE_BYTES], raw_key[NONCE_BYTES:], aad)
        raw_value = _unb64(sealed.value)
        return AESGCM(data_key).decrypt(raw_value[:NONCE_BYTES], raw_value[NONCE_BYTES:], aad).decode()
    except (InvalidTag, binascii.Error, ValueError) as exc:
        raise SecretKeyError(f"Secret {name} could not be decrypted (tampered or wrong key)") from exc
