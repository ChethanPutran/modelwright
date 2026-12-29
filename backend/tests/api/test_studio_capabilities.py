"""GET /model-studio/capabilities (ISS-0582): what this server can train, from its registries and settings."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.schemas.studio_capabilities import StudioCapabilities
from backend.core.engines.ml.training.programs import PROGRAMS
from backend.core.engines.model_studio.components import COMPONENTS
from backend.core.platform.config import settings
from backend.main import app

URL = "/api/v1/model-studio/capabilities"


def _read() -> StudioCapabilities:
    response = TestClient(app).get(URL)
    assert response.status_code == 200, response.text
    return StudioCapabilities.model_validate(response.json())


def test_it_lists_the_registries_and_the_cpu() -> None:
    found = _read()
    assert [p.id for p in found.programs] == list(PROGRAMS)
    assert "accuracy" in next(t for t in found.tasks if t.id == "classification").metrics
    assert found.components.count == len(COMPONENTS) and found.components.hash == _read().components.hash
    assert found.devices[0].kind == "cpu" and (found.devices[0].memory_bytes or 0) > 0


@pytest.mark.parametrize(
    ("setting", "value", "reason"),
    [("CUSTOM_CODE_EXECUTION", "off", "does not run custom code"), ("CUSTOM_CODE_ISOLATION", "container", "container")],
)
def test_it_says_why_custom_code_cannot_be_trained(
    monkeypatch: pytest.MonkeyPatch, setting: str, value: str, reason: str
) -> None:
    assert _read().custom_code.training is True
    monkeypatch.setattr(settings, setting, value)
    custom = _read().custom_code
    assert custom.training is False and reason in (custom.reason or "")
