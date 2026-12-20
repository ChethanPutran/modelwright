"""An artifact registered more than once is named by its production version, else its first registration (ISS-0268)."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.features.registry.store import RegistryStore

URI = "/app/var/models/training/abc"


@pytest.mark.asyncio
async def test_the_first_registration_names_an_artifact_until_one_is_in_production(tmp_path: Path) -> None:
    store = RegistryStore(f"sqlite+aiosqlite:///{tmp_path / 'registry.db'}")
    try:
        for name in ("ui-tiny", "ui-made"):
            await store.create_model("p", name, "image_classification", None, "asha")
            await store.add_version("p", name, URI, created_by="asha")
        first = (await store.versions_by_uri("p", URI))[0]
        assert (first["model_name"], first["version"]) == ("ui-tiny", 1)  # not the newest registration
        await store.add_version("p", "ui-made", URI, stage="production", created_by="asha")
        named = (await store.versions_by_uri("p", URI))[0]
        assert (named["model_name"], named["version"], named["stage"]) == ("ui-made", 2, "production")
    finally:
        await store.close()
