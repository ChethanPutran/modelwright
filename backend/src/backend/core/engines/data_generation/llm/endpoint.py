"""Which model servers a generator may call: public HTTPS endpoints, and private ones only when an operator listed
their base URL in ``DATA_GENERATION_LLM_URLS``. The base URL comes from a user's generator, so without this check a
generator could make the API reach internal services and write their answers into a dataset (SSRF, as ISS-0023 for
scrapers)."""

from __future__ import annotations

import socket
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit

from backend.core.engines.data_collection.sources import is_public_address
from backend.core.engines.data_generation.llm.base import LLMError

Resolve = Callable[[str], list[str]]


def resolve_host(host: str) -> list[str]:
    """Every address ``host`` resolves to (an IP literal resolves to itself)."""
    try:
        return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})
    except OSError as exc:
        raise LLMError(f"Cannot resolve {host}: {exc}", "settings.base_url") from exc


def _listed(url: str, allowed: Iterable[str]) -> bool:
    normalised = url.rstrip("/") + "/"
    return any(normalised.startswith(prefix.rstrip("/") + "/") for prefix in allowed if prefix.strip())


def check_base_url(url: str, allowed: Iterable[str], resolve: Resolve = resolve_host) -> str:
    """``url`` without a trailing slash when a generator may call it; LLMError naming ``base_url`` otherwise."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise LLMError("The base URL must be an http(s) URL such as https://api.example.com/v1", "settings.base_url")
    if parts.username or parts.password:
        raise LLMError("Put the key in a project secret, not in the base URL", "settings.base_url")
    clean = url.strip().rstrip("/")
    if _listed(clean, allowed):
        return clean
    if parts.scheme != "https":
        raise LLMError(
            "A public model server must use https; a server on a private network must be listed by an administrator "
            "(Settings: Private model servers for data generators)",
            "settings.base_url",
        )
    addresses = resolve(parts.hostname)
    if not addresses or not all(is_public_address(a) for a in addresses):
        raise LLMError(
            f"{parts.hostname} is on a private network; an administrator must list {clean} under "
            "Private model servers for data generators (DATA_GENERATION_LLM_URLS)",
            "settings.base_url",
        )
    return clean
