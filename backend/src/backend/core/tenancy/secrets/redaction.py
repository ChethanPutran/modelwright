"""Remove a project's secret values from text before it is stored or shown (ISS-0604).

A step can print a secret it was given (a request URL, an error of a client library). ``redactor_for`` returns a
function that replaces every value of the project's secrets, and the credentials in URLs, with ``***``. The values are
read again after ``REFRESH_SECONDS``; a value that was rotated or deleted meanwhile stays hidden, since a running step
may still hold it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from sqlalchemy.exc import SQLAlchemyError

from backend.core.platform.settings_catalog import mask_url_credentials
from backend.core.tenancy.secrets.crypto import SecretKeyError
from backend.core.tenancy.secrets.store import SecretStore, get_secret_store

logger = logging.getLogger(__name__)

Redactor = Callable[[str], str]
MASK = "***"
REFRESH_SECONDS = 15.0
MIN_CHARS = 6  # a shorter value ("on", "1234") would also blank ordinary words and numbers

_values: dict[tuple[int, str], tuple[float, frozenset[str]]] = {}  # (store, project) -> (read at, values seen)


def _parts(value: str) -> set[str]:
    """The value and, for one of several lines (a JSON key file), each line: logs are cut at line ends."""
    return {p for p in (value, value.strip(), *(line.strip() for line in value.splitlines())) if len(p) >= MIN_CHARS}


async def _known_values(store: SecretStore, project_id: str) -> frozenset[str]:
    key = (id(store), project_id)
    read_at, known = _values.get(key, (float("-inf"), frozenset()))
    if time.monotonic() - read_at < REFRESH_SECONDS:
        return known
    try:
        known |= {part for value in await store.values(project_id) for part in _parts(value)}
    except (SQLAlchemyError, OSError, SecretKeyError):
        logger.exception("Could not read the secrets of project %s to hide them in its logs", project_id)
    _values[key] = (time.monotonic(), known)
    return known


async def redactor_for(project_id: str) -> Redactor:
    """The function that hides the project's secrets in a text."""
    values = sorted(await _known_values(get_secret_store(), project_id), key=len, reverse=True)

    def redact(text: str) -> str:
        for value in values:
            text = text.replace(value, MASK)
        return mask_url_credentials(text)

    return redact
