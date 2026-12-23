"""The explorer's synthetic filter (D25 §3): a data-pipeline build records which rows are synthetic, and the rows and
samples routes return only the synthetic or only the original ones."""

from __future__ import annotations

import csv
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from data_pipelines.test_engine import edges, image_folder, node, upload_folder
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import datasets as dataset_routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets import variants
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_pipelines import DataPipelineBuildConfig, build_dataset
from backend.core.platform.config import settings


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatasetStore:
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    return DatasetStore(tmp_path / "uploads", 2**22)


@pytest.fixture
def client(store: DatasetStore, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(store))
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = "default"
        return await call_next(request)

    app.include_router(dataset_routes.router, prefix="/api/v1")
    with TestClient(app) as test_client:
        yield test_client


def build(store: DatasetStore, document: dict[str, Any]) -> dict[str, Any]:
    config = DataPipelineBuildConfig(project_id="default", document=document)
    return build_dataset(config, execution_id=None, datasets=store, control=lambda: None, report=lambda *a, **k: None)


def test_table_rows_filter_by_variant(client: TestClient, store: DatasetStore, tmp_path: Path) -> None:
    table = tmp_path / "rows.csv"
    with table.open("w", newline="") as f:
        csv.writer(f).writerows([["score", "city"], *[[10 + i, f"city-{i}"] for i in range(6)]])
    built = build(
        store,
        {
            "nodes": [
                node("src", "table_file", path=str(table)),
                node("syn", "synthesize", copies=2, apply_to="all", mark_column=""),
                node("out", "write_dataset", dataset="mixed", format="csv"),
            ],
            "edges": edges(("src", "syn"), ("syn", "out")),
        },
    )

    def cities(variant: str | None) -> list[str]:
        params = {"variant": variant} if variant else {}
        body = client.get(f"/api/v1/datasets/{built['dataset_id']}/rows", params=params).json()
        column = [c["name"] for c in body["columns"]].index("city")
        return [row[column] for row in body["rows"]]

    everything = cities(None)
    assert len(everything) == 18 and len(cities("synthetic")) == 12
    assert cities("original") == [f"city-{i}" for i in range(6)]  # no marker column: only the sidecar tells them apart
    assert sorted(cities("original") + cities("synthetic")) == sorted(everything)
    assert client.get(f"/api/v1/datasets/{built['dataset_id']}/rows", params={"variant": "fake"}).status_code == 422


def test_image_samples_filter_by_variant(client: TestClient, store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    built = build(
        store,
        {
            "nodes": [
                node("src", "image_folder", dataset_id=dataset_id),
                node("clean", "remove_bad_files"),
                node("syn", "synthesize", method="image_augment", apply_to="all"),
                node("out", "write_dataset", dataset="pets-more", format="image_folder"),
            ],
            "edges": edges(("src", "clean"), ("clean", "syn"), ("syn", "out")),
        },
    )

    def paths(variant: str | None) -> set[str]:
        params = {"limit": 500, **({"variant": variant} if variant else {})}
        body = client.get(f"/api/v1/datasets/{built['dataset_id']}/samples", params=params).json()
        return {item["path"] for item in body["items"]}

    synthetic, original = paths("synthetic"), paths("original")
    assert len(synthetic) == len(original) == built["rows"] // 2
    assert synthetic | original == paths(None) and not synthetic & original


def test_an_upload_has_only_original_rows(client: TestClient, store: DatasetStore, tmp_path: Path) -> None:
    dataset_id = upload_folder(store, image_folder(tmp_path / "pets"))
    meta = store.get(dataset_id)

    assert variants.read(meta) is None
    assert paths_count(client, dataset_id, "synthetic") == 0
    assert paths_count(client, dataset_id, "original") == paths_count(client, dataset_id, None)


def paths_count(client: TestClient, dataset_id: str, variant: str | None) -> int:
    params = {"limit": 500, **({"variant": variant} if variant else {})}
    return len(client.get(f"/api/v1/datasets/{dataset_id}/samples", params=params).json()["items"])
