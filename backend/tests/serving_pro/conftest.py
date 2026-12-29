"""Every test here runs with the fast serving plugin registered, installed or not."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from first_party_plugins import registered


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-serving-pro"):
        yield
