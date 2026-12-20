"""D22 §5: every saved revision of a pipeline definition is kept, so a run or a canvas stage can name one."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.features.workspace.store import DefinitionNotFoundError, WorkspaceStore


@pytest.mark.asyncio
async def test_a_saved_revision_can_be_read_after_later_saves(tmp_path: Path) -> None:
    store = WorkspaceStore(f"sqlite+aiosqlite:///{tmp_path / 'ws.db'}")
    made = await store.create_definition("p", "clean", {"nodes": [{"id": "a"}]}, None, kind="data")
    second = await store.update_definition("p", made["id"], "clean v2", {"nodes": [{"id": "b"}]}, 1, None, kind="data")
    await store.update_definition("p", made["id"], "clean v3", {"nodes": [{"id": "c"}]}, 2, None, kind="data")
    assert second["revision"] == 2
    first = await store.get_revision("p", made["id"], 1, kind="data")
    assert first["revision"] == 1 and first["document"] == {"nodes": [{"id": "a"}]} and first["name"] == "clean"
    assert (await store.get_revision("p", made["id"], 3, kind="data"))["document"] == {"nodes": [{"id": "c"}]}
    with pytest.raises(DefinitionNotFoundError, match="no revision 9"):
        await store.get_revision("p", made["id"], 9, kind="data")
    with pytest.raises(DefinitionNotFoundError):
        await store.get_revision("other-project", made["id"], 1, kind="data")
    await store.delete_definition("p", made["id"], kind="data")
    with pytest.raises(DefinitionNotFoundError):
        await store.get_revision("p", made["id"], 1, kind="data")
    await store.close()
