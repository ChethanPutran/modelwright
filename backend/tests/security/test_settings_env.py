"""ISS-0022: the API can no longer change the server's environment, and the env listing hides URL credentials."""

from __future__ import annotations

import logging

from backend.api.routes.settings import router
from backend.core.platform.logging_config import RedactingFormatter, mask_url_credentials


def test_env_can_only_be_read() -> None:
    methods = {m for r in router.routes if getattr(r, "path", "").endswith("/env") for m in r.methods}
    assert methods == {"GET"}


def test_url_credentials_are_masked() -> None:
    assert mask_url_credentials("redis://:s3cret@redis:6379/0") == "redis://***@redis:6379/0"
    assert mask_url_credentials("postgresql://app:pw@db/llm") == "postgresql://***@db/llm"
    assert mask_url_credentials("redis://localhost:6379/0") == "redis://localhost:6379/0"
    assert mask_url_credentials("/app/var/data") == "/app/var/data"


def test_the_log_hides_the_password_of_an_address():
    """ISS-0660: the dispatcher wrote REDIS_URL with its password into the log."""
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "started (redis=%s)", ("redis://:s3cret@redis:6379/0",), None)
    assert RedactingFormatter("%(message)s").format(record) == "started (redis=redis://***@redis:6379/0)"
