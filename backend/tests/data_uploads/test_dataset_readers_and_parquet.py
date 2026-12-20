"""ISS-0244 (a dataset that something reads is not deleted) and ISS-0243 (Parquet preview and columns)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import datasets as dataset_routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.labeling.models import LabelingTaskRow
from backend.core.features.labeling.store import get_labeling_store, reset_labeling_store
from backend.core.features.workspace.store import DATA, get_workspace_store, reset_workspace_store
from backend.core.pipeline.engine.artifact_files import describe
from backend.core.platform.config import settings

URL = "/api/v1/datasets"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    asyncio.run(reset_labeling_store())
    asyncio.run(reset_workspace_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    store = DatasetStore(tmp_path / "uploads", 2**24)
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(store))
    app = FastAPI()

    @app.middleware("http")
    async def project(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(dataset_routes.router, prefix="/api/v1")
    with TestClient(app) as client:
        yield {"client": client, "store": store, "tmp": tmp_path}
    asyncio.run(reset_labeling_store())
    asyncio.run(reset_workspace_store())


def _csv(env: dict[str, Any], name: str = "people.csv") -> dict[str, Any]:
    return env["store"].create(name, "default", lambda folder: _write(folder / name))


def _write(path: Path) -> Path:
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    return path


def test_a_dataset_with_readers_is_not_deleted_and_the_refusal_names_them(env: dict[str, Any]) -> None:
    client = env["client"]
    meta = _csv(env)
    portal = client.portal
    assert portal is not None
    task = LabelingTaskRow(
        id="lt_1",
        project_id="default",
        name="grade rows",
        dataset_id=meta["id"],
        dataset_version="v1",
        task_label="q",
        classes=[],
        tools=["class"],
        tool_keys={},
        class_noun=None,
        queue_order="sequential",
        suggestion_model=None,
        created_by_id="a",
        created_by_name="A",
        created_at=datetime.now(UTC),
    )
    portal.call(get_labeling_store().create_task, task, [])
    document = {"nodes": [{"id": "n1", "step": "source", "settings": {"dataset_id": meta["id"]}}], "edges": []}
    portal.call(get_workspace_store().create_definition, "default", "clean people", document, None, DATA)

    refused = client.delete(f"{URL}/{meta['id']}")
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert "labeling task 'grade rows'" in detail and "data pipeline 'clean people'" in detail
    assert Path(meta["path"]).exists()
    assert client.delete(f"{URL}/{meta['id']}", headers={"X-Project-Id": "other"}).status_code == 404  # not visible

    portal.call(get_labeling_store().delete_task, "default", "lt_1")
    still = client.delete(f"{URL}/{meta['id']}")
    assert still.status_code == 409 and "labeling" not in still.json()["detail"]
    other = _csv(env, "other.csv")  # an unrelated dataset is deleted as before
    assert client.delete(f"{URL}/{other['id']}").status_code == 204
    assert client.delete(f"{URL}/{other['id']}").status_code == 404


def test_parquet_preview_and_columns_are_read(tmp_path: Path) -> None:
    folder = tmp_path / "train"
    folder.mkdir()
    frame = pd.DataFrame({"text": [f"row {i}" for i in range(9)], "label": list(range(9)), "score": [0.5] * 9})
    frame.to_parquet(folder / "0000.parquet")
    details = describe(str(tmp_path))
    preview = details["preview"]
    assert preview["file"] == "train/0000.parquet" and preview["truncated"] is True and len(preview["lines"]) == 5
    assert '"text": "row 0"' in preview["lines"][0]
    assert [c["name"] for c in preview["columns"]] == ["text", "label", "score"]
    columns = explorer.columns(tmp_path)
    assert list(columns) == ["text", "label", "score"] and columns["label"] == "int64" and columns["score"] == "double"


def test_a_broken_parquet_file_has_no_columns_and_no_rows(tmp_path: Path) -> None:
    (tmp_path / "bad.parquet").write_bytes(b"not parquet")
    assert explorer.columns(tmp_path) == {}
    assert explorer.parquet_head(tmp_path / "bad.parquet", 3) == []
