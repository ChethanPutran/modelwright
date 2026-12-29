"""What the platform says and keeps while the assistant plugin is not installed, and what its model settings show."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries

from backend.core.features.assistant import AssistantModel, get_assistant_store, reset_assistant_store
from backend.core.platform.config import settings
from backend.core.tenancy.identity import store as identity
from backend.main import app

API = "/api/v1/assistant/conversations"
CONTEXT = {"kind": "pipeline", "pipeline": {"name": "kept", "nodes": [], "edges": []}, "graph_id": None}


def test_without_the_plugin_conversations_are_kept_and_the_routes_name_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(identity.reset_identity_store())
    asyncio.run(reset_assistant_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    created = asyncio.run(get_assistant_store().create("default", "kept", CONTEXT, None))
    client = TestClient(app)
    with without_plugin_entries("feature"):
        refused = client.get(f"{API}/{created['id']}")
        assert refused.status_code == 501
        assert refused.json()["detail"] == (
            "The assistant is not available: install or enable the Assistant plugin on the Plugins screen"
        )
        assert client.post(API, json={"context": CONTEXT}).status_code == 501
    assert client.get(f"{API}/{created['id']}").json()["title"] == "kept"
    asyncio.run(reset_assistant_store())
    asyncio.run(identity.reset_identity_store())


def test_the_model_settings_do_not_show_the_key() -> None:
    assert "k-123" not in repr(AssistantModel("anthropic", "m", 30, api_key="k-123"))
