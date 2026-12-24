"""Data sources (d21 "DataSources", D22 §3.2): the provider catalog, storage connections with a live status, and
Hugging Face Hub search, details and import through a fake HTTP client (no network)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.routes import data_sources as data_source_routes
from backend.core.engines.data_collection.sources import HttpError
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_sources import (
    DataSourceService,
    get_data_source_store,
    reset_data_source_store,
    storage_browser,
)
from backend.core.features.data_sources.connections import check_s3
from backend.core.features.data_sources.models import StorageConnectionRow
from backend.core.features.stages import data_jobs
from backend.core.platform.config import settings
from backend.dependencies.data import get_data_source_service

from .data_jobs_harness import Harness, local_orchestrator

URL = "/api/v1/data-sources"
REF = "eye-research/aptos-2019"
PARQUET = "https://huggingface.co/api/datasets/eye-research/aptos-2019/parquet/default/train/0.parquet"


class FakeHub:
    """Answers the Hub and dataset-viewer URLs the service calls, and records them."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.downloads: list[str] = []
        self.tokens: list[str | None] = []
        self.table: pa.Table = pa.table({"id": [1, 2], "label": [0, 3]})
        self.download_steps = 1  # progress reports per download (a slow download reports many)
        self.license: str | None = "cc-by-4.0"
        self.no_parquet = False  # the viewer refuses the Parquet list (gated without a token, or not converted)

    async def request(
        self, url: str, *, params: dict[str, Any] | None = None, as_json: bool = False
    ) -> tuple[Any, str]:
        self.calls.append((url, dict(params or {})))
        if url == "https://huggingface.co/api/datasets":
            hits = [
                {"id": REF, "downloads": 48200, "tags": ["license:cc-by-4.0"], "description": "APTOS fundus  photos"},
                {"id": "lab/messidor", "downloads": 100, "tags": ["license:cc-by-nc-4.0"], "description": "Grades"},
                {"id": "x/gated", "downloads": 5, "tags": [], "gated": "auto", "description": ""},
            ]
            return hits[: int((params or {}).get("limit", 100))], url
        if url == f"https://huggingface.co/api/datasets/{REF}":
            return {
                "id": REF,
                "gated": False,
                "cardData": {"license": self.license} if self.license else {},
                "siblings": [{"rfilename": "README.md"}, {"rfilename": "data/train.parquet"}],
            }, url
        if url == "https://datasets-server.huggingface.co/info":
            info = {
                "default": {
                    "features": {
                        "image": {"_type": "Image"},
                        "label": {"_type": "ClassLabel"},
                        "id": {"dtype": "int64", "_type": "Value"},
                    },
                    "splits": {"train": {"num_examples": 2}, "test": {"num_examples": 1}},
                }
            }
            return {"dataset_info": info}, url
        if url == "https://datasets-server.huggingface.co/size":
            return {"size": {"dataset": {"num_bytes_parquet_files": 1234}}}, url
        if url == "https://datasets-server.huggingface.co/parquet" and self.no_parquet:
            raise HttpError(url, 401)
        if url == "https://datasets-server.huggingface.co/parquet":
            files = [
                {"config": "default", "split": "train", "url": PARQUET, "filename": "0000.parquet", "size": 900},
                {"config": "default", "split": "test", "url": PARQUET, "filename": "0000.parquet", "size": 900},
            ]
            return {"parquet_files": files}, url
        raise HttpError(url, 404)

    async def download(self, url: str, dest: Path, on_progress: Callable[[int, int | None], Awaitable[None]]) -> None:
        self.downloads.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(self.table, dest)
        for _ in range(self.download_steps):
            await on_progress(dest.stat().st_size, dest.stat().st_size)
            if self.download_steps > 1:
                await asyncio.sleep(0.01)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    asyncio.run(reset_data_source_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    datasets = DatasetStore(tmp_path / "uploads", 2**22)
    fake = FakeHub()

    @asynccontextmanager
    async def http(token: str | None = None) -> AsyncIterator[FakeHub]:
        fake.tokens.append(token)
        yield fake

    secrets: dict[str, str] = {}

    async def read_secret(project_id: str, name: str, reader: str) -> str:
        if name not in secrets:
            raise PermissionError("no such secret in this project")
        return secrets[name]

    monkeypatch.setattr(data_jobs, "hub_http", http)
    monkeypatch.setattr(data_jobs, "read_secret", read_secret)
    made: list[tuple[str, str | None]] = []  # (provider, credentials) of every connector the service made
    fakes: dict[str, Any] = {}

    def connector_factory(provider_id: str, credentials: str | None) -> Any:
        made.append((provider_id, credentials))
        return fakes[provider_id]

    monkeypatch.setattr(data_jobs, "connector_factory", connector_factory)
    sources: dict[str, Any] = {}  # connection URI -> the storage source standing in for it
    reads: list[tuple[str, str | None]] = []  # (URI, credentials) of every source the service made

    def source_factory(provider_id: str, uri: str, credentials: str | None) -> Any:
        if uri not in sources:  # no stand-in registered: the real factory (it refuses kinds that are not built)
            return storage_browser.make_source(provider_id, uri, credentials)
        reads.append((uri, credentials))
        return sources[uri]

    monkeypatch.setattr(data_jobs, "source_factory", source_factory)
    app = FastAPI()

    @app.middleware("http")
    async def project(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(data_source_routes.router, prefix="/api/v1")
    with TestClient(app) as client, local_orchestrator(client, monkeypatch, datasets) as harness:
        async def secret_check(project_id: str, name: str) -> bool:
            return name in secrets

        service = DataSourceService(get_data_source_store(), datasets, harness.jobs, http, read_secret, secret_check, connector_factory, source_factory)
        app.dependency_overrides[get_data_source_service] = lambda: service
        yield {
            "client": client,
            "fake": fake,
            "harness": harness,
            "records": harness.records,
            "datasets": datasets,
            "tmp": tmp_path,
            "secrets": secrets,
            "connectors": fakes,
            "made": made,
            "sources": sources,
            "reads": reads,
        }
    asyncio.run(reset_data_source_store())


def _wait(env: dict[str, Any], job_id: str) -> dict[str, Any]:
    """The import job's record once its run ended (it runs on the orchestrator, ISS-0200)."""
    harness: Harness = env["harness"]
    return harness.wait(job_id)


def test_providers_say_what_is_built(env: dict[str, Any]) -> None:
    providers = {p["id"]: p for p in env["client"].get(f"{URL}/providers").json()}
    assert providers["huggingface"]["status"] == "available" and providers["huggingface"]["sort_options"]
    assert all(providers[p]["status"] == "available" for p in ("kaggle", "openml", "torchvision", "gcs", "azure", "hf_bucket"))
    # Hubs with their own connector have one sort choice, so the screen searches; Kaggle also needs a credentials secret.
    assert all(providers[p]["sort_options"] for p in ("kaggle", "openml", "torchvision"))
    assert providers["kaggle"]["needs_secret"] and not providers["openml"]["needs_secret"]
    assert providers["s3"]["kind"] == "storage" and providers["zenodo"]["status"] == "coming_soon"
    assert env["client"].get(f"{URL}/zenodo/search", params={"q": "x"}).status_code == 501
    assert env["client"].get(f"{URL}/nope/filters").status_code == 404


def test_filters_are_suggested_from_the_project_data(env: dict[str, Any]) -> None:
    chips = env["client"].get(f"{URL}/huggingface/filters").json()
    assert not any(c["suggested"] for c in chips)

    def build(folder: Path) -> Path:
        (folder / "pets" / "cat").mkdir(parents=True)
        (folder / "pets" / "cat" / "a.png").write_bytes(b"\x89PNG")
        return folder / "pets"

    env["datasets"].create("pets.zip", "default", build)
    suggested = {c["id"] for c in env["client"].get(f"{URL}/huggingface/filters").json() if c["suggested"]}
    assert suggested == {"task_categories:image-classification", "task_categories:object-detection", "modality:image"}
    other = env["client"].get(f"{URL}/huggingface/filters", headers={"X-Project-Id": "other"}).json()
    assert not any(c["suggested"] for c in other)


def test_search_maps_results_assesses_licences_and_pages(env: dict[str, Any]) -> None:
    page = (
        env["client"]
        .get(
            f"{URL}/huggingface/search",
            params={"q": "retina", "limit": 2, "filters": "license:cc-by-4.0", "sort": "updated"},
        )
        .json()
    )
    assert [i["ref"] for i in page["items"]] == [REF, "lab/messidor"] and page["next_cursor"] == "2"
    first = page["items"][0]
    assert first["description"] == "APTOS fundus photos" and first["license"] == "cc-by-4.0"
    assert first["assessment"]["level"] == "good" and first["imported"] is None and page["total"] is None
    assert page["items"][1]["assessment"]["text"] == "Non-commercial licence"
    _, params = env["fake"].calls[-1]
    assert params["search"] == "retina" and params["filter"] == "license:cc-by-4.0" and params["sort"] == "lastModified"
    rest = env["client"].get(f"{URL}/huggingface/search", params={"q": "retina", "limit": 2, "cursor": "2"}).json()
    assert [i["ref"] for i in rest["items"]] == ["x/gated"] and rest["next_cursor"] is None
    assert rest["items"][0]["assessment"]["level"] == "warning"
    assert env["client"].get(f"{URL}/huggingface/search", params={"filters": "domain:medical"}).status_code == 422


def test_details_read_the_repo_and_the_dataset_viewer(env: dict[str, Any]) -> None:
    details = env["client"].get(f"{URL}/huggingface/details", params={"ref": REF}).json()
    assert details["license"] == "cc-by-4.0" and details["size_bytes"] == 1234 and not details["has_remote_code"]
    assert details["configs"] == [
        {"name": "default", "splits": [{"name": "train", "rows": 2}, {"name": "test", "rows": 1}]}
    ]
    assert details["columns"] == [
        {"name": "image", "type": "Image"},
        {"name": "label", "type": "ClassLabel"},
        {"name": "id", "type": "int64"},
    ]
    assert env["client"].get(f"{URL}/huggingface/details", params={"ref": "nobody/none"}).status_code == 404
    assert env["client"].get(f"{URL}/huggingface/details", params={"ref": "../etc/passwd"}).status_code == 422


def test_import_downloads_parquet_into_a_dataset_and_marks_the_result(env: dict[str, Any]) -> None:
    accepted = env["client"].post(
        f"{URL}/huggingface/imports",
        json={"ref": REF, "config": None, "splits": ["train"], "dataset_id": None, "name": "aptos"},
    )
    assert accepted.status_code == 202, accepted.text
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["kind"] == "table" and meta["name"] == "aptos" and meta["imported_from"]["ref"] == REF
    assert [p.relative_to(meta["path"]).as_posix() for p in Path(meta["path"]).rglob("*.parquet")] == [
        "train/0000.parquet"
    ]
    assert env["fake"].downloads == [PARQUET]

    hits = env["client"].get(f"{URL}/huggingface/search", params={"q": "retina"}).json()["items"]
    assert hits[0]["imported"]["dataset_id"] == meta["id"] and hits[0]["imported"]["version"] == "v1"
    other = env["client"].get(f"{URL}/huggingface/search", params={"q": "retina"}, headers={"X-Project-Id": "other"})
    assert other.json()["items"][0]["imported"] is None

    # Both splits, as the next version of the same dataset.
    again = env["client"].post(
        f"{URL}/huggingface/imports", json={"ref": REF, "splits": [], "dataset_id": meta["id"], "name": None}
    )
    record = _wait(env, again.json()["job_id"])
    assert record["metrics"]["dataset_version"] == "v2"

    bad_split = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": ["validation"]})
    failed = _wait(env, bad_split.json()["job_id"])
    assert failed["status"] == "failed" and "no split validation" in failed["error"]
    missing = env["client"].post(
        f"{URL}/huggingface/imports", json={"ref": REF, "splits": [], "dataset_id": "0123456789ab"}
    )
    assert missing.status_code == 404


def test_import_refuses_data_over_the_size_cap(env: dict[str, Any]) -> None:
    env["datasets"].max_bytes = 1000
    accepted = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": []})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "failed" and "limit" in record["error"] and env["fake"].downloads == []


def _png(colour: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_table() -> pa.Table:
    """Rows as the Hub stores an Image and a ClassLabel feature in Parquet."""
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    features = {
        "image": {"_type": "Image"},
        "label": {"_type": "ClassLabel", "names": ["healthy", "mild"]},
        "id": {"dtype": "int64", "_type": "Value"},
    }
    table = pa.table(
        {
            "image": pa.array(
                [{"bytes": _png((200, 0, 0)), "path": "a.png"}, {"bytes": _png((0, 0, 200)), "path": None}, None],
                type=image,
            ),
            "label": [0, 1, 1],
            "id": [1, 2, 3],
        }
    )
    return table.replace_schema_metadata({b"huggingface": json.dumps({"info": {"features": features}}).encode()})


def test_an_image_dataset_is_imported_as_an_image_folder(env: dict[str, Any]) -> None:
    env["fake"].table = _image_table()
    accepted = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": [], "name": "fundus"})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["kind"] == "image_folder"
    root = Path(meta["path"])
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.png"))
    assert files == ["healthy/test-000001.png", "healthy/train-000001.png", "mild/test-000002.png", "mild/train-000002.png"]
    with (root / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {(r["split"], r["label"], r["id"]) for r in rows} == {
        ("train", "healthy", "1"),
        ("train", "mild", "2"),
        ("test", "healthy", "1"),
        ("test", "mild", "2"),
    }
    images = meta["imported_from"]["images"]
    assert images == {"image_column": "image", "label_column": "label", "images": 4, "skipped": 2}
    assert not any(root.rglob("*.parquet"))


def _caption_table() -> pa.Table:
    """Image rows with a caption string, a caption list, and rows that cannot be used."""
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    red, blue = _png((200, 0, 0)), _png((0, 0, 200))
    return pa.table(
        {
            "image": pa.array(
                [
                    {"bytes": red, "path": None},
                    {"bytes": red, "path": None},  # the same picture again: stored once
                    {"bytes": blue, "path": None},
                    {"bytes": b"not an image", "path": None},
                    {"bytes": blue, "path": None},  # no caption
                ],
                type=image,
            ),
            "text": ["a red square,\n  \"quoted\"", "red again", "a blue square", "broken", ""],
            "all_text": [["a", "b"], ["c"], ["d"], ["e"], []],
            "id": [1, 2, 3, 4, 5],
        }
    )


def _import_captions(env: dict[str, Any], **body: Any) -> Any:
    return env["client"].post(
        f"{URL}/huggingface/imports", json={"ref": REF, "splits": ["train"], "name": "pairs", **body}
    )


def test_an_image_dataset_is_imported_with_its_captions_as_image_text_pairs(env: dict[str, Any]) -> None:
    env["fake"].table = _caption_table()
    accepted = _import_captions(env, caption_column="text")
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["kind"] == "image_text"
    root = Path(meta["path"])
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["caption"] for r in rows] == ['a red square, "quoted"', "red again", "a blue square"]
    assert {r["license"] for r in rows} == {"cc-by-4.0"} and {r["source"] for r in rows} == {f"huggingface:{REF}"}
    assert rows[0]["image"] == rows[1]["image"] and (rows[0]["width"], rows[0]["height"]) == (8, 8)
    assert len(list((root / "images").iterdir())) == 2  # content-addressed: equal pictures are one file
    assert all((root / r["image"]).is_file() for r in rows)
    imported = meta["imported_from"]["images"]
    assert imported["pairs"] == 3 and imported["images"] == 2 and imported["skipped"] == 2  # the broken image and the empty caption
    assert not any(root.rglob("*.parquet"))


def test_a_caption_list_gives_one_row_per_caption(env: dict[str, Any]) -> None:
    env["fake"].table = _caption_table()
    record = _wait(env, _import_captions(env, caption_column="all_text").json()["job_id"])
    root = Path(env["datasets"].get(record["metrics"]["dataset_id"])["path"])
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["caption"] for r in rows] == ["a", "b", "c", "d"]


def test_a_caption_import_refuses_a_licence_that_is_not_clearly_open_until_accepted(env: dict[str, Any]) -> None:
    env["fake"].table = _caption_table()
    for licence in ("cc-by-nc-4.0", None):
        env["fake"].license = licence
        refused = _import_captions(env, caption_column="text")
        assert refused.status_code == 422 and "accept_license" in refused.json()["detail"], refused.text
    env["fake"].license = "cc-by-nc-4.0"
    record = _wait(env, _import_captions(env, caption_column="text", accept_license=True).json()["job_id"])
    assert record["status"] == "completed", record
    root = Path(env["datasets"].get(record["metrics"]["dataset_id"])["path"])
    assert json.loads((root / "manifest.jsonl").read_text().splitlines()[0])["license"] == "cc-by-nc-4.0"


def test_a_caption_import_names_the_problem_when_the_columns_do_not_fit(env: dict[str, Any]) -> None:
    env["fake"].table = _caption_table()
    record = _wait(env, _import_captions(env, caption_column="id").json()["job_id"])
    assert record["status"] == "failed" and "not a text column" in str(record), record
    env["fake"].table = pa.table({"text": ["a"], "id": [1]})
    record = _wait(env, _import_captions(env, caption_column="text").json()["job_id"])
    assert record["status"] == "failed" and "no image column" in str(record), record


def test_a_gated_import_reads_its_token_from_the_secret_store(env: dict[str, Any]) -> None:
    refused = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": [], "token_secret": "hf"})
    assert refused.status_code == 422 and "cannot be read" in refused.text
    env["secrets"]["hf"] = "hf_secret_token"
    accepted = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": [], "token_secret": "hf"})
    assert _wait(env, accepted.json()["job_id"])["status"] == "completed"
    assert env["fake"].tokens[-1] == "hf_secret_token"
    assert "hf_secret_token" not in str(env["records"])


def test_a_dataset_without_parquet_files_fails_with_what_to_do(env: dict[str, Any]) -> None:
    env["fake"].no_parquet = True
    accepted = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": []})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "failed" and "token_secret" in record["error"] and "loading script" in record["error"]


def test_a_stopped_import_is_cancelled_and_leaves_no_staging(env: dict[str, Any]) -> None:
    env["fake"].download_steps = 10_000
    accepted = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": []})
    job_id = accepted.json()["job_id"]
    portal = env["client"].portal
    assert portal is not None
    deadline = time.monotonic() + 10
    while not env["fake"].downloads and time.monotonic() < deadline:
        time.sleep(0.01)
    portal.call(env["harness"].orchestrator.control_job, UUID(job_id), "stop")
    record = _wait(env, job_id)
    assert record["status"] == "cancelled"
    assert not any((env["datasets"].root / ".imports").glob("*/*"))
    rows = portal.call(get_data_source_store().imports, "default")
    assert [r.status for r in rows] == ["cancelled"]


def test_imports_left_running_by_a_previous_process_are_failed_at_start(env: dict[str, Any]) -> None:
    store = get_data_source_store()
    portal = env["client"].portal
    assert portal is not None
    row = portal.call(store.start_import, "default", "huggingface", REF, None, [], "job-1")
    assert portal.call(store.fail_unfinished) == 1
    assert [r.status for r in portal.call(store.imports, "default")] == ["failed"]
    assert row.status == "running" and portal.call(store.fail_unfinished) == 0


def test_connections_are_checked_live(env: dict[str, Any]) -> None:
    store = get_data_source_store()
    folder = env["tmp"] / "raw"
    folder.mkdir()
    asyncio.run(store.add_connection("default", "local", str(folder), "read_write", None, "asha"))
    asyncio.run(store.add_connection("default", "local", str(env["tmp"] / "gone"), "read_only", None, "asha"))
    asyncio.run(store.add_connection("default", "s3", "s3://retina-raw", "read_only", "S3_KEYS", "asha"))
    asyncio.run(store.add_connection("default", "azure", "az://box", "read_only", None, "asha"))
    listed = env["client"].get(f"{URL}/connections").json()
    assert [(c["provider_id"], c["status"]) for c in listed] == [
        ("local", "connected"),
        ("local", "error"),
        ("s3", "error"),
        ("azure", "error"),
    ]
    assert listed[0]["status_note"] == "local folder" and "cannot be read" in listed[2]["detail"]
    assert env["client"].get(f"{URL}/connections", headers={"X-Project-Id": "other"}).json() == []


def test_a_local_folder_connection_shows_its_path_relative_to_the_application_root() -> None:
    from backend.core.features.data_sources.connections import view
    from backend.core.features.data_sources.models import StorageConnectionRow
    from backend.core.platform.config import settings

    row = StorageConnectionRow(id="sc_1", project_id="default", provider_id="local", uri=str(settings.REPO_ROOT / "var" / "data" / "raw"), access="read_only")
    assert view(row, ("connected", None, None))["display_uri"] == "var/data/raw"
    s3 = StorageConnectionRow(id="sc_2", project_id="default", provider_id="s3", uri="s3://bucket/x", access="read_only")
    assert view(s3, ("connected", None, None))["display_uri"] == "s3://bucket/x"


def test_connections_can_be_added_edited_and_removed(env: dict[str, Any]) -> None:
    client, folder = env["client"], env["tmp"] / "raw"
    folder.mkdir()
    env["secrets"]["S3_KEYS"] = "AKIA:topsecretvalue"

    made = client.post(f"{URL}/connections", json={"provider_id": "local", "uri": str(folder), "access": "read_write"})
    assert made.status_code == 201, made.text
    assert made.json()["status"] == "connected" and made.json()["secret_name"] is None
    cid = made.json()["id"]
    # The screen shows a folder under the application root relative to it; one outside the root keeps its path.
    assert made.json()["uri"] == str(folder) and made.json()["display_uri"] == str(folder)

    s3 = client.post(
        f"{URL}/connections", json={"provider_id": "s3", "uri": "s3://retina-raw/fundus/", "secret_name": "S3_KEYS"}
    )
    assert s3.status_code == 201 and s3.json()["uri"] == "s3://retina-raw/fundus" and s3.json()["secret_name"] == "S3_KEYS"
    assert "topsecretvalue" not in s3.text and "topsecretvalue" not in client.get(f"{URL}/connections").text

    changed = client.patch(f"{URL}/connections/{cid}", json={"access": "read_only"})
    assert changed.status_code == 200 and changed.json()["access"] == "read_only" and changed.json()["uri"] == str(folder)
    cleared = client.patch(f"{URL}/connections/{s3.json()['id']}", json={"secret_name": None})
    assert cleared.status_code == 200 and cleared.json()["secret_name"] is None

    assert client.delete(f"{URL}/connections/{cid}").status_code == 204
    assert client.delete(f"{URL}/connections/{cid}").status_code == 404
    assert [c["id"] for c in client.get(f"{URL}/connections").json()] == [s3.json()["id"]]


def test_connection_requests_are_validated(env: dict[str, Any]) -> None:
    client = env["client"]

    def post(**body: Any) -> Any:
        return client.post(f"{URL}/connections", json={"access": "read_only", **body})

    assert post(provider_id="gcs", uri="s3://b").status_code == 422  # the URI must fit the provider
    assert post(provider_id="azure", uri="gs://b").status_code == 422
    assert post(provider_id="gcs", uri="gs://b", secret_name="NOPE").status_code == 422
    assert post(provider_id="huggingface", uri="x").status_code == 422  # a hub, not storage
    assert post(provider_id="s3", uri="https://x").status_code == 422
    assert post(provider_id="local", uri="relative/dir").status_code == 422
    assert post(provider_id="local", uri="/etc").status_code == 422  # outside the folders steps may read
    assert post(provider_id="s3", uri="s3://b", secret_name="NOPE").status_code == 422
    assert post(provider_id="local", uri=str(env["tmp"]), secret_name="X").status_code == 422
    assert client.post(f"{URL}/connections", json={"provider_id": "s3", "uri": "s3://b", "access": "root"}).status_code == 422
    assert client.patch(f"{URL}/connections/sc_nope", json={"access": "read_only"}).status_code == 404

    made = post(provider_id="s3", uri="s3://b")
    other = {"X-Project-Id": "other"}
    assert client.patch(f"{URL}/connections/{made.json()['id']}", json={"access": "read_write"}, headers=other).status_code == 404
    assert client.delete(f"{URL}/connections/{made.json()['id']}", headers=other).status_code == 404
    assert len(client.get(f"{URL}/connections").json()) == 1


def test_connection_form_lists_the_built_storage_kinds(env: dict[str, Any]) -> None:
    form = env["client"].get(f"{URL}/forms/connection").json()
    fields = {f["key"]: f for f in form["fields"]}
    assert [o["value"] for o in fields["provider_id"]["options"]] == ["s3", "local", "gcs", "azure", "hf_bucket"]
    assert [o["value"] for o in fields["access"]["options"]] == ["read_only", "read_write"]
    assert fields["secret_name"]["source"] == "secrets"


def test_s3_check_uses_head_bucket_and_reports_refusals() -> None:
    from botocore.exceptions import ClientError

    class FakeS3:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.calls: list[str] = []

        def head_bucket(self, **kwargs: Any) -> None:
            self.calls.append(kwargs["Bucket"])
            if self.fail:
                raise ClientError({"Error": {"Code": "403"}}, "HeadBucket")

        def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs["Prefix"])
            return {}

    row = StorageConnectionRow(
        id="sc_1", project_id="default", provider_id="s3", uri="s3://raw/fundus", access="read_only"
    )
    ok = FakeS3(False)
    assert check_s3(row, None, ok) == ("connected", None, "read only") and ok.calls == ["raw", "fundus"]
    assert check_s3(row, None, FakeS3(True))[1] == "S3 refused the check (403)"
    bad = StorageConnectionRow(id="sc_2", project_id="default", provider_id="s3", uri="http://x", access="read_only")
    assert check_s3(bad, None, FakeS3(False))[0] == "error"


class FakeKaggleApi:
    """The slice of ``KaggleApi`` the connector uses."""

    def __init__(self) -> None:
        self.downloads: list[str] = []

    def dataset_list(self, search: str | None = None, page: int = 1) -> list[Any]:
        item = SimpleNamespace(ref="zynicide/wine-reviews", title="Wine", subtitle="130k reviews", download_count=7, total_bytes=51, license_name="CC BY-NC-SA 4.0")
        return [item] if not search or search in "wine" else []

    def dataset_list_files(self, ref: str) -> Any:
        return SimpleNamespace(files=[SimpleNamespace(name="reviews.csv", total_bytes=51)])

    def dataset_download_files(self, ref: str, path: str, unzip: bool, quiet: bool) -> None:
        self.downloads.append(ref)
        (Path(path) / "reviews.csv").write_text("id,points\n1,90\n2,88\n")


def test_kaggle_search_details_and_import_use_the_secret(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.connectors import KaggleConnector

    api = FakeKaggleApi()
    env["connectors"]["kaggle"] = KaggleConnector(api)
    env["secrets"]["KAGGLE_LOGIN"] = "asha:key123"
    client = env["client"]

    page = client.get(f"{URL}/kaggle/search", params={"q": "wine", "token_secret": "KAGGLE_LOGIN"}).json()
    assert page["items"][0]["ref"] == "zynicide/wine-reviews" and page["items"][0]["assessment"]["level"] == "warning"
    assert env["made"][0] == ("kaggle", "asha:key123")
    assert client.get(f"{URL}/kaggle/search", params={"q": "wine", "token_secret": "MISSING"}).status_code == 422
    assert client.get(f"{URL}/kaggle/filters").json() == []
    details = client.get(f"{URL}/kaggle/details", params={"ref": "zynicide/wine-reviews", "token_secret": "KAGGLE_LOGIN"})
    assert details.json()["columns"] == [{"name": "reviews.csv", "type": "file"}]
    assert client.get(f"{URL}/kaggle/details", params={"ref": "no spaces", "token_secret": "KAGGLE_LOGIN"}).status_code == 422

    accepted = client.post(
        f"{URL}/kaggle/imports",
        json={"ref": "zynicide/wine-reviews", "splits": [], "name": "wine", "token_secret": "KAGGLE_LOGIN"},
    )
    assert accepted.status_code == 202, accepted.text
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["imported_from"]["provider"] == "kaggle" and api.downloads == ["zynicide/wine-reviews"]
    assert (Path(meta["path"]) / "reviews.csv").is_file()
    hit = client.get(f"{URL}/kaggle/search", params={"q": "wine", "token_secret": "KAGGLE_LOGIN"}).json()["items"][0]
    assert hit["imported"]["dataset_id"] == meta["id"]


def test_a_connector_import_over_the_size_cap_fails_and_cleans_up(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.connectors import KaggleConnector

    api = FakeKaggleApi()
    api.dataset_list_files = lambda ref: SimpleNamespace(files=[SimpleNamespace(name="big", total_bytes=2**30)])  # type: ignore[method-assign]
    env["connectors"]["kaggle"] = KaggleConnector(api)
    accepted = env["client"].post(f"{URL}/kaggle/imports", json={"ref": "a/b", "splits": [], "name": "big"})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "failed" and "limit" in record["error"] and api.downloads == []
    assert not any((env["datasets"].root / ".imports").glob("*/*"))


def test_openml_search_and_import_write_one_parquet_table(env: dict[str, Any]) -> None:
    import pandas as pd

    from backend.core.features.data_sources.connectors import OpenMLConnector

    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "class": ["a", "b", "a"]})

    class Dataset:
        name, default_target_attribute, licence, features = "iris", "class", "Public", {}

        def get_data(self, dataset_format: str, target: str | None) -> tuple[Any, ...]:
            return frame, None, None, None

    listing = pd.DataFrame({"did": [61, 62], "name": ["iris", "wine"], "NumberOfInstances": [150, 178], "NumberOfFeatures": [5, 14]})
    api = SimpleNamespace(
        datasets=SimpleNamespace(
            list_datasets=lambda **kw: listing, get_dataset=lambda did, download_data=True: Dataset()
        )
    )
    env["connectors"]["openml"] = OpenMLConnector(api)
    client = env["client"]
    items = client.get(f"{URL}/openml/search", params={"q": "IRI"}).json()["items"]
    assert [i["ref"] for i in items] == ["61"] and "150 rows" in items[0]["description"]
    assert client.post(f"{URL}/openml/imports", json={"ref": "iris", "splits": []}).status_code == 422
    accepted = client.post(f"{URL}/openml/imports", json={"ref": "61", "splits": [], "name": "iris"})
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["kind"] == "table" and meta["imported_from"]["target"] == "class"
    assert len(pq.read_table(next(Path(meta["path"]).rglob("*.parquet")))) == 3


def test_torchvision_dataset_becomes_an_image_folder(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.connectors import TorchvisionConnector

    class FakeMnist:
        classes = ["0 - zero", "1 - one"]

        def __init__(self, root: str, train: bool, download: bool) -> None:
            assert download and Path(root).name == ".scratch"
            self.n = 3 if train else 1

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, index: int) -> tuple[Image.Image, int]:
            return Image.new("L", (4, 4), index * 40), index % 2

    env["connectors"]["torchvision"] = TorchvisionConnector(SimpleNamespace(MNIST=FakeMnist))
    client = env["client"]
    assert next(i["ref"] for i in client.get(f"{URL}/torchvision/search", params={"q": "mni"}).json()["items"]) == "MNIST"
    assert client.get(f"{URL}/torchvision/details", params={"ref": "MNIST"}).json()["configs"][0]["splits"][1]["rows"] == 10000
    assert client.post(f"{URL}/torchvision/imports", json={"ref": "Nope", "splits": []}).status_code == 422
    record = _wait(env, client.post(f"{URL}/torchvision/imports", json={"ref": "MNIST", "splits": [], "name": "mnist"}).json()["job_id"])
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    rows = list(csv.DictReader((Path(meta["path"]) / "manifest.csv").open()))
    assert len(rows) == 4 and {r["split"] for r in rows} == {"train", "test"}
    assert (Path(meta["path"]) / rows[0]["file"]).is_file() and meta["imported_from"]["images"] == 4


def test_gcs_check_reads_the_bucket_and_reports_refusals() -> None:
    from backend.core.features.data_sources.connections import check_gcs

    class Bucketless:
        def __init__(self, fail: bool) -> None:
            self.fail, self.calls = fail, []

        def get_bucket(self, name: str) -> None:
            self.calls.append(name)
            if self.fail:
                raise PermissionError("403 forbidden")

        def list_blobs(self, bucket: str, prefix: str, max_results: int) -> list[str]:
            self.calls.append(prefix)
            return []

    row = StorageConnectionRow(id="sc_1", project_id="d", provider_id="gcs", uri="gs://raw/fundus", access="read_write")
    ok = Bucketless(False)
    assert check_gcs(row, None, ok) == ("connected", None, "read and write") and ok.calls == ["raw", "fundus"]
    assert check_gcs(row, None, Bucketless(True))[1] == "GCS refused the check (PermissionError)"
    bad = StorageConnectionRow(id="sc_2", project_id="d", provider_id="gcs", uri="s3://x", access="read_only")
    assert check_gcs(bad, None, Bucketless(False))[0] == "error"


def test_azure_check_reads_the_container_and_reports_refusals() -> None:
    from backend.core.features.data_sources.connections import check_azure

    class Container:
        def __init__(self, fail: bool) -> None:
            self.fail, self.prefixes = fail, []

        def get_container_properties(self) -> None:
            if self.fail:
                raise ConnectionError("no route")

        def list_blobs(self, name_starts_with: str) -> list[str]:
            self.prefixes.append(name_starts_with)
            return []

    class Service:
        def __init__(self, fail: bool) -> None:
            self.container = Container(fail)

        def get_container_client(self, name: str) -> Container:
            assert name == "box"
            return self.container

    row = StorageConnectionRow(id="sc_1", project_id="d", provider_id="azure", uri="az://box/raw", access="read_only")
    service = Service(False)
    assert check_azure(row, None, service) == ("connected", None, "read only") and service.container.prefixes == ["raw"]
    assert check_azure(row, None, Service(True))[1] == "Azure refused the check (ConnectionError)"
    assert check_azure(row, None)[1].startswith("An Azure connection needs a secret")


# ------------------------------------------------------------------ browsing and importing from a connection


class FakeS3:
    """The few S3 calls a storage source makes, over a dict of key -> bytes (listing sizes can be overridden)."""

    def __init__(self, objects: dict[str, bytes], sizes: dict[str, int] | None = None) -> None:
        self.objects = objects
        self.sizes = sizes or {}
        self.reads: list[str] = []

    def _size(self, key: str) -> int:
        return self.sizes.get(key, len(self.objects[key]))

    def list_objects_v2(self, **args: Any) -> dict[str, Any]:
        prefix, delimiter = args["Prefix"], args.get("Delimiter")
        keys = sorted(k for k in self.objects if k.startswith(prefix))
        folders: list[str] = []
        files: list[str] = []
        for key in keys:
            rest = key[len(prefix) :]
            if delimiter and delimiter in rest:
                folder = prefix + rest.split(delimiter)[0] + delimiter
                if folder not in folders:
                    folders.append(folder)
            else:
                files.append(key)
        items = [("folder", f) for f in folders] + [("file", f) for f in files]
        start = int(args.get("ContinuationToken") or 0)
        page = items[start : start + int(args.get("MaxKeys", 1000))]
        more = start + len(page) < len(items)
        return {
            "CommonPrefixes": [{"Prefix": k} for kind, k in page if kind == "folder"],
            "Contents": [{"Key": k, "Size": self._size(k), "LastModified": None} for kind, k in page if kind == "file"],
            "IsTruncated": more,
            "NextContinuationToken": str(start + len(page)) if more else None,
        }

    def head_object(self, **args: Any) -> dict[str, Any]:
        from botocore.exceptions import ClientError

        if args["Key"] not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {"ContentLength": self._size(args["Key"])}

    def get_object(self, **args: Any) -> dict[str, Any]:
        self.reads.append(args["Key"])
        return {"Body": io.BytesIO(self.objects[args["Key"]])}


def _bucket() -> FakeS3:
    return FakeS3(
        {
            "data/labels.csv": b"id,label\n1,circle\n",
            "data/train/circle/a.png": b"AAA",
            "data/train/square/b.png": b"BBBB",
            "data/train/": b"",  # a console-made folder marker
            "data/notes.txt": b"hello",
            "other/skip.txt": b"x",
        }
    )


def _add_connection(provider: str, uri: str, secret: str | None = None) -> str:
    row = asyncio.run(get_data_source_store().add_connection("default", provider, uri, "read_only", secret, "asha"))
    return str(row.id)


def test_paths_that_could_leave_the_root_are_refused() -> None:
    from backend.core.features.data_sources.models import DataSourceError
    from backend.core.features.data_sources.storage_browser import clean_path

    assert clean_path("") == "" and clean_path("/train/circle/") == "train/circle"
    for bad in ("../etc", "train/../../x", "a//b", "./a", "a\\b", "a\x00b", "x" * 2000):
        with pytest.raises(DataSourceError):
            clean_path(bad)


def test_an_s3_source_lists_folders_then_files_in_pages_and_skips_folder_markers() -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    source = S3Source(_bucket(), "bucket", "data")
    entries, cursor = source.children("", None, 10)
    assert [(e.kind, e.path) for e in entries] == [
        ("folder", "train"),
        ("file", "labels.csv"),
        ("file", "notes.txt"),
    ]
    assert cursor is None and entries[1].size == 18
    first, cursor = source.children("", None, 2)
    second, end = source.children("", cursor, 2)
    assert [e.path for e in first + second] == ["train", "labels.csv", "notes.txt"] and end is None
    inside, _ = source.children("train", None, 10)
    assert [(e.name, e.path) for e in inside] == [("circle", "train/circle"), ("square", "train/square")]


def test_an_s3_source_walks_a_file_or_every_file_below_a_folder() -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    source = S3Source(_bucket(), "bucket", "data")
    assert list(source.walk("labels.csv")) == [("labels.csv", 18)]
    assert list(source.walk("train")) == [("train/circle/a.png", 3), ("train/square/b.png", 4)]
    assert sorted(p for p, _ in source.walk("")) == ["labels.csv", "notes.txt", "train/circle/a.png", "train/square/b.png"]
    assert list(source.walk("missing")) == []


def test_a_local_source_stays_inside_its_folder(tmp_path: Path) -> None:
    from backend.core.features.data_sources.models import DataSourceError
    from backend.core.features.data_sources.storage_browser import LocalSource

    root, outside = tmp_path / "raw", tmp_path / "secret"
    (root / "train").mkdir(parents=True)
    outside.mkdir()
    (root / "train" / "a.txt").write_text("a")
    (outside / "key.txt").write_text("private")
    (root / "link").symlink_to(outside)
    (root / "train" / "leak.txt").symlink_to(outside / "key.txt")
    source = LocalSource(root)
    entries, _ = source.children("", None, 10)
    assert [e.path for e in entries if e.kind == "folder"] == ["link", "train"]  # listed, but not followed:
    with pytest.raises(DataSourceError, match="outside"):
        source.children("link", None, 10)
    assert [p for p, _ in source.walk("")] == ["train/a.txt"]  # the link out is skipped
    with pytest.raises(DataSourceError, match="outside"):
        list(source.walk("train/leak.txt"))
    with pytest.raises(DataSourceError, match="outside"):
        source.read("train/leak.txt", tmp_path / "out.txt", lambda n: None)


def test_browsing_a_connection_lists_one_page_at_a_time(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    cid = _add_connection("s3", "s3://bucket/data", "S3_KEYS")
    env["secrets"]["S3_KEYS"] = "AKIA:topsecretvalue"
    env["sources"]["s3://bucket/data"] = S3Source(_bucket(), "bucket", "data")
    client = env["client"]

    page = client.get(f"{URL}/connections/{cid}/objects", params={"limit": 2})
    assert page.status_code == 200, page.text
    body = page.json()
    assert body["root"] == "s3://bucket/data" and body["path"] == "" and body["next_cursor"] is not None
    assert [(e["kind"], e["path"]) for e in body["entries"]] == [("folder", "train"), ("file", "labels.csv")]
    assert env["reads"][-1] == ("s3://bucket/data", "AKIA:topsecretvalue") and "topsecretvalue" not in page.text
    rest = client.get(f"{URL}/connections/{cid}/objects", params={"limit": 2, "cursor": body["next_cursor"]}).json()
    assert [e["path"] for e in rest["entries"]] == ["notes.txt"] and rest["next_cursor"] is None
    inner = client.get(f"{URL}/connections/{cid}/objects", params={"path": "train"}).json()
    assert [e["path"] for e in inner["entries"]] == ["train/circle", "train/square"]


def test_browsing_refuses_bad_requests_with_a_reason(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.data_sources import connections

    def no_sdk(credentials: str | None) -> Any:
        raise ImportError("google.cloud")

    monkeypatch.setattr(connections, "gcs_client", no_sdk)
    cid = _add_connection("s3", "s3://bucket/data")
    gcs = _add_connection("gcs", "gs://bucket")
    client = env["client"]
    assert client.get(f"{URL}/connections/sc_nope/objects").status_code == 404
    assert client.get(f"{URL}/connections/{cid}/objects", params={"path": "../x"}).status_code == 422
    assert client.get(f"{URL}/connections/{cid}/objects", headers={"X-Project-Id": "other"}).status_code == 404
    assert client.get(f"{URL}/connections/{cid}/objects", params={"limit": 0}).status_code == 422
    unavailable = client.get(f"{URL}/connections/{gcs}/objects")  # the SDK is not installed here, or is faked away
    assert unavailable.status_code == 501 and "package is not installed" in unavailable.json()["detail"]
    env["secrets"].clear()
    locked = _add_connection("s3", "s3://bucket/locked", "NOT_ALLOWED")
    refused = client.get(f"{URL}/connections/{locked}/objects")
    assert refused.status_code == 422 and "secret cannot be read" in refused.json()["detail"]


def test_a_broken_listing_is_reported_not_raised(env: dict[str, Any]) -> None:
    class Down:
        def children(self, path: str, cursor: str | None, limit: int) -> Any:
            raise ConnectionError("endpoint refused")

    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = Down()
    response = env["client"].get(f"{URL}/connections/{cid}/objects")
    assert response.status_code == 502 and "endpoint refused" in response.json()["detail"]


def _import(env: dict[str, Any], cid: str, **body: Any) -> dict[str, Any]:
    accepted = env["client"].post(f"{URL}/connections/{cid}/imports", json=body)
    assert accepted.status_code == 202, accepted.text
    return _wait(env, accepted.json()["job_id"])


def test_picked_files_and_folders_become_a_dataset_that_keeps_their_layout(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    bucket = _bucket()
    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(bucket, "bucket", "data")
    record = _import(env, cid, paths=["train", "labels.csv", "train/circle"], name="retina")
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    root = Path(meta["path"])
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) == [
        "labels.csv",
        "train/circle/a.png",
        "train/square/b.png",
    ]
    assert (root / "train/square/b.png").read_bytes() == b"BBBB"
    assert meta["files"] == 3 and meta["name"] == "retina"
    assert meta["imported_from"] == {
        "provider": "s3",
        "ref": "s3://bucket/data",
        "paths": ["train", "labels.csv", "train/circle"],
        "files": 3,
        "bytes": 25,
    }
    assert sorted(bucket.reads) == ["data/labels.csv", "data/train/circle/a.png", "data/train/square/b.png"]  # once each
    assert not any((env["datasets"].root / ".imports").glob("*/*"))
    rows = env["client"].portal.call(get_data_source_store().imports, "default")
    assert [(r.status, r.dataset_id) for r in rows] == [("completed", meta["id"])]


def test_one_picked_file_becomes_a_one_file_dataset_and_a_second_import_adds_a_version(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(_bucket(), "bucket", "data")
    first = _import(env, cid, paths=["labels.csv"], name="labels")
    meta = env["datasets"].get(first["metrics"]["dataset_id"])
    assert Path(meta["path"]).name == "labels.csv" and Path(meta["path"]).is_file() and meta["kind"] == "table"
    second = _import(env, cid, paths=["notes.txt"], dataset_id=meta["id"])
    again = env["datasets"].get(second["metrics"]["dataset_id"])
    assert again["name"] == "labels" and second["metrics"]["dataset_version"] == "v2"


def test_the_root_pick_covers_the_other_picks_and_the_default_name_is_the_last_folder(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(_bucket(), "bucket", "data")
    record = _import(env, cid, paths=["", "train"])
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert meta["name"] == "data" and meta["files"] == 4 and meta["imported_from"]["paths"] == [""]


def test_an_import_reads_the_connections_secret_in_the_job(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    env["secrets"]["S3_KEYS"] = "AKIA:topsecretvalue"
    cid = _add_connection("s3", "s3://bucket/data", "S3_KEYS")
    env["sources"]["s3://bucket/data"] = S3Source(_bucket(), "bucket", "data")
    record = _import(env, cid, paths=["notes.txt"])
    assert record["status"] == "completed"
    assert env["reads"] == [("s3://bucket/data", "AKIA:topsecretvalue")]
    assert "topsecretvalue" not in json.dumps(record, default=str)


def test_a_local_folder_connection_can_be_imported(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import LocalSource

    folder = env["tmp"] / "raw"
    (folder / "img").mkdir(parents=True)
    (folder / "img" / "one.txt").write_text("1")
    (folder / "two.txt").write_text("22")
    cid = _add_connection("local", str(folder))
    env["sources"][str(folder)] = LocalSource(folder)
    record = _import(env, cid, paths=["img", "two.txt"], name="raw")
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    assert sorted(p.name for p in Path(meta["path"]).rglob("*") if p.is_file()) == ["one.txt", "two.txt"]


def test_an_import_request_is_checked_before_a_job_starts(env: dict[str, Any]) -> None:
    cid = _add_connection("s3", "s3://bucket/data")
    client = env["client"]
    assert client.post(f"{URL}/connections/{cid}/imports", json={"paths": []}).status_code == 422
    assert client.post(f"{URL}/connections/{cid}/imports", json={"paths": ["../x"]}).status_code == 422
    assert client.post(f"{URL}/connections/{cid}/imports", json={"paths": ["a"], "dataset_id": "nope"}).status_code == 404
    assert client.post(f"{URL}/connections/sc_nope/imports", json={"paths": ["a"]}).status_code == 404
    env["secrets"].clear()
    locked = _add_connection("s3", "s3://bucket/locked", "NOT_ALLOWED")
    assert client.post(f"{URL}/connections/{locked}/imports", json={"paths": ["a"]}).status_code == 422
    assert env["records"] == {} or not [r for r in env["records"].values() if r.get("status") == "running"]


@pytest.mark.parametrize(
    ("paths", "sizes", "expect"),
    [
        (["train"], {"data/train/circle/a.png": 3 * 2**20, "data/train/square/b.png": 3 * 2**20}, "dataset limit"),
        (["train/nothing"], {}, "holds no files"),
    ],
)
def test_a_selection_over_the_cap_or_without_files_fails_before_any_download(
    env: dict[str, Any], paths: list[str], sizes: dict[str, int], expect: str
) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    bucket = FakeS3(_bucket().objects, sizes)
    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(bucket, "bucket", "data")
    record = _import(env, cid, paths=paths)
    assert record["status"] == "failed" and expect in record["error"], record
    assert bucket.reads == [] and not any((env["datasets"].root / ".imports").glob("*/*"))
    rows = env["client"].portal.call(get_data_source_store().imports, "default")
    assert [r.status for r in rows] == ["failed"]


def test_a_file_that_grows_past_the_cap_while_downloading_stops_the_import(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    big = FakeS3({"data/a.bin": b"x" * (2**22 + 10)}, sizes={"data/a.bin": 100})  # listed small, really large
    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(big, "bucket", "data")
    record = _import(env, cid, paths=["a.bin"])
    assert record["status"] == "failed" and "limit" in record["error"], record
    assert not any((env["datasets"].root / ".imports").glob("*/*")) and env["datasets"].list("default") == []


def test_two_files_that_would_share_a_stored_name_are_refused(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    clash = FakeS3({"data/a b.txt": b"1", "data/a:b.txt": b"2"})  # both become the same safe file name
    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(clash, "bucket", "data")
    record = _import(env, cid, paths=["a b.txt", "a:b.txt"])
    assert record["status"] == "failed" and "would be stored as" in record["error"], record


def test_a_stopped_storage_import_is_cancelled_and_leaves_no_staging(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import S3Source

    class Slow(FakeS3):
        def get_object(self, **args: Any) -> dict[str, Any]:
            super().get_object(**args)
            return {"Body": SlowBody()}

    class SlowBody:
        def read(self, n: int) -> bytes:
            time.sleep(0.01)
            return b"x" * 1024

        def close(self) -> None:
            return None

    slow = Slow({"data/a.bin": b""}, sizes={"data/a.bin": 2**21})
    cid = _add_connection("s3", "s3://bucket/data")
    env["sources"]["s3://bucket/data"] = S3Source(slow, "bucket", "data")
    accepted = env["client"].post(f"{URL}/connections/{cid}/imports", json={"paths": ["a.bin"]})
    job_id = accepted.json()["job_id"]
    portal = env["client"].portal
    assert portal is not None
    deadline = time.monotonic() + 10
    while not slow.reads and time.monotonic() < deadline:
        time.sleep(0.01)
    portal.call(env["harness"].orchestrator.control_job, UUID(job_id), "stop")
    record = _wait(env, job_id)
    assert record["status"] == "cancelled", record
    assert not any((env["datasets"].root / ".imports").glob("*/*"))
    assert [r.status for r in portal.call(get_data_source_store().imports, "default")] == ["cancelled"]


# ------------------------------------------------------------------ Hugging Face buckets


class FakeHfBucket:
    """The few ``HfApi`` bucket calls a connection makes, over a dict of path -> bytes. Listings are full paths from
    the bucket root, like the real API. A recursive listing matches ``prefix`` by string start (so ``data`` also lists
    ``data2/...``), the worst case the source must filter."""

    def __init__(self, files: dict[str, bytes], private: bool = False, down: bool = False) -> None:
        self.files, self.private, self.down = files, private, down
        self.tokens: list[Any] = []
        self.downloads: list[str] = []

    def _gate(self, token: Any) -> None:
        import httpx
        from huggingface_hub.errors import HfHubHTTPError

        self.tokens.append(token)
        if self.down:
            raise httpx.ConnectError("unreachable")
        if self.private and not token:
            raise HfHubHTTPError("not found", response=httpx.Response(404, request=httpx.Request("GET", "https://hf.co")))

    def bucket_info(self, bucket_id: str, *, token: Any = None) -> SimpleNamespace:
        self._gate(token)
        return SimpleNamespace(id=bucket_id)

    def list_bucket_tree(self, bucket_id: str, prefix: str | None = None, *, recursive: bool | None = None, token: Any = None) -> Iterator[Any]:
        self._gate(token)
        base = (prefix or "").rstrip("/")
        seen: set[str] = set()
        for path in sorted(self.files):
            if recursive:
                if path.startswith(base):  # a string match: "data" also lists "data2/..." (the source filters it out)
                    yield SimpleNamespace(type="file", path=path, size=len(self.files[path]), mtime=None, uploaded_at=None)
                continue
            if base and not path.startswith(base + "/"):
                continue
            rest = path[len(base) :].lstrip("/")
            if "/" not in rest:
                yield SimpleNamespace(type="file", path=path, size=len(self.files[path]), mtime=None, uploaded_at=None)
            else:
                folder = (base + "/" if base else "") + rest.split("/")[0]
                if folder not in seen:
                    seen.add(folder)
                    yield SimpleNamespace(type="directory", path=folder, uploaded_at=None)

    def get_bucket_paths_info(self, bucket_id: str, paths: list[str], *, token: Any = None) -> Iterator[Any]:
        self._gate(token)
        for path in paths:
            if path in self.files:
                yield SimpleNamespace(type="file", path=path, size=len(self.files[path]))

    def download_bucket_files(self, bucket_id: str, files: list[tuple[str, str]], *, raise_on_missing_files: bool = False, token: Any = None) -> None:
        self._gate(token)
        for source, target in files:
            self.downloads.append(source)
            Path(target).write_bytes(self.files[source])


def _hf_files() -> dict[str, bytes]:
    return {
        "data/labels.csv": b"id,label\n1,circle\n",
        "data/train/circle/a.png": b"AAA",
        "data/train/square/b.png": b"BBBB",
        "data/notes.txt": b"hello",
        "data2/other.txt": b"not in the connection",
        "top.txt": b"x",
    }


def _hf_row(uri: str = "hf://buckets/asha/retina/data", access: str = "read_only") -> StorageConnectionRow:
    return StorageConnectionRow(id="sc_1", project_id="default", provider_id="hf_bucket", uri=uri, access=access)


def test_a_hugging_face_bucket_uri_names_a_namespace_and_a_bucket() -> None:
    from backend.core.features.data_sources import connection_rules
    from backend.core.features.data_sources.connections import hf_bucket_location
    from backend.core.features.data_sources.models import DataSourceError

    assert hf_bucket_location("hf://buckets/chethansputran222/modelwright") == ("chethansputran222/modelwright", "")
    assert hf_bucket_location("hf://buckets/asha/retina/raw/train/") == ("asha/retina", "raw/train")
    for bad in ("s3://asha/retina", "hf://buckets/asha", "hf://buckets//retina", "hf://datasets/asha/retina", "hf://buckets/"):
        with pytest.raises(ValueError, match=r"Hugging Face bucket|bucket URI"):
            hf_bucket_location(bad)
        with pytest.raises(DataSourceError):
            connection_rules.check_uri("hf_bucket", bad)
    assert connection_rules.check_uri("hf_bucket", " hf://buckets/asha/retina/ ") == "hf://buckets/asha/retina"
    connection_rules.check_secret_use("hf_bucket", "HF_TOKEN")  # a token secret is allowed


def test_the_hugging_face_bucket_check_reads_the_bucket_anonymously_unless_a_secret_is_named() -> None:
    from backend.core.features.data_sources.connections import check_hf_bucket

    public = FakeHfBucket(_hf_files())
    assert check_hf_bucket(_hf_row(), None, public) == ("connected", None, "read only")
    assert public.tokens == [False, False]  # bucket_info and the listing under the folder: never the server's token
    private = FakeHfBucket(_hf_files(), private=True)
    status, detail, _ = check_hf_bucket(_hf_row(access="read_write"), None, private)
    assert status == "error" and "(404)" in str(detail) and "needs a secret holding a token" in str(detail)
    assert check_hf_bucket(_hf_row(access="read_write"), "hf_secret_value", private) == ("connected", None, "read and write")
    assert private.tokens[-1] == "hf_secret_value"
    assert check_hf_bucket(_hf_row(), None, FakeHfBucket({}, down=True))[1] == "Hugging Face cannot be reached: ConnectError"
    assert check_hf_bucket(_hf_row("s3://x"), None, public)[0] == "error"


def test_a_hugging_face_source_lists_a_page_at_a_time_inside_its_folder() -> None:
    from backend.core.features.data_sources.storage_browser import HfBucketSource

    source = HfBucketSource(FakeHfBucket(_hf_files()), "asha/retina", "data", False)
    first, cursor = source.children("", None, 2)
    assert [(e.kind, e.path) for e in first] == [("file", "labels.csv"), ("file", "notes.txt")] and cursor == "2"
    rest, cursor = source.children("", cursor, 2)
    assert [(e.kind, e.path) for e in rest] == [("folder", "train")] and cursor is None  # data2/ is not in the folder
    inner, _ = source.children("train", None, 10)
    assert [(e.kind, e.path, e.name) for e in inner] == [("folder", "train/circle", "circle"), ("folder", "train/square", "square")]
    entry = source.children("", None, 1)[0][0]
    assert entry.size == len(_hf_files()["data/labels.csv"])


def test_a_hugging_face_source_walks_and_reads_files_with_paths_relative_to_its_folder(tmp_path: Path) -> None:
    from backend.core.features.data_sources.storage_browser import HfBucketSource

    api = FakeHfBucket(_hf_files())
    source = HfBucketSource(api, "asha/retina", "data", "tok")
    assert sorted(source.walk("")) == [("labels.csv", 18), ("notes.txt", 5), ("train/circle/a.png", 3), ("train/square/b.png", 4)]
    assert sorted(source.walk("train/circle")) == [("train/circle/a.png", 3)]
    assert list(source.walk("notes.txt")) == [("notes.txt", 5)]
    seen: list[int] = []
    assert source.read("train/square/b.png", tmp_path / "out" / "b.png", seen.append) == 4
    assert (tmp_path / "out" / "b.png").read_bytes() == b"BBBB" and seen == [4]
    assert api.downloads == ["data/train/square/b.png"] and set(map(str, api.tokens)) == {"tok"}


def test_a_hugging_face_bucket_connection_is_added_checked_browsed_and_imported(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import HfBucketSource

    uri = "hf://buckets/asha/retina/data"
    env["secrets"]["HF_TOKEN"] = "hf_secretvalue"
    env["sources"][uri] = HfBucketSource(FakeHfBucket(_hf_files(), private=True), "asha/retina", "data", "hf_secretvalue")
    client = env["client"]
    added = client.post(f"{URL}/connections", json={"provider_id": "hf_bucket", "uri": uri, "access": "read_only", "secret_name": "HF_TOKEN"})
    assert added.status_code == 201, added.text
    assert "hf_secretvalue" not in added.text
    cid = added.json()["id"]
    page = client.get(f"{URL}/connections/{cid}/objects", params={"path": "train"})
    assert page.status_code == 200 and [e["path"] for e in page.json()["entries"]] == ["train/circle", "train/square"]
    assert env["reads"][-1] == (uri, "hf_secretvalue")
    record = _import(env, cid, paths=["train", "labels.csv"], name="retina-raw")
    assert record["status"] == "completed", record
    root = Path(env["datasets"].get(record["metrics"]["dataset_id"])["path"])
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) == [
        "labels.csv", "train/circle/a.png", "train/square/b.png",
    ]
    bad = client.post(f"{URL}/connections", json={"provider_id": "hf_bucket", "uri": "hf://buckets/asha", "access": "read_only"})
    assert bad.status_code in (400, 422) and "namespace" in bad.text


# ---- GCS and Azure Blob sources (ISS-0467): fakes that page like the SDKs ---------------------------------------------

LAYOUT = {
    "data/labels.csv": b"id,label\n1,circle\n",
    "data/train/circle/a.png": b"AAA",
    "data/train/square/b.png": b"BBBB",
    "data/train/": b"",  # a console-made folder marker
    "data/notes.txt": b"hello",
    "other/skip.txt": b"x",
}


def _delimited(objects: dict[str, bytes], prefix: str, delimiter: str | None) -> list[tuple[str, str]]:
    """(kind, name) under ``prefix``: sub-folders (with the delimiter) once each, then objects, as the SDKs list."""
    folders: list[str] = []
    files: list[str] = []
    for key in sorted(k for k in objects if k.startswith(prefix)):
        rest = key[len(prefix) :]
        if delimiter and delimiter in rest:
            folder = prefix + rest.split(delimiter)[0] + delimiter
            if folder not in folders:
                folders.append(folder)
        else:
            files.append(key)
    return [("folder", f) for f in folders] + [("file", f) for f in files]


class FakeGcsBlob:
    def __init__(self, objects: dict[str, bytes], name: str) -> None:
        self.objects, self.name = objects, name
        self.size = len(objects[name]) if name in objects else None
        self.updated = None

    def open(self, mode: str, chunk_size: int) -> io.BytesIO:
        assert mode == "rb" and chunk_size > 0
        return io.BytesIO(self.objects[self.name])


class FakeGcsListing:
    """``client.list_blobs``: iterating gives every blob; ``pages`` gives one page with ``prefixes``, after which
    ``next_page_token`` is known."""

    def __init__(self, objects: dict[str, bytes], prefix: str, delimiter: str | None, limit: int | None, token: str | None) -> None:
        self.objects, self.items = objects, _delimited(objects, prefix, delimiter)
        self.start, self.limit = int(token or 0), limit or len(self.items) or 1
        self.next_page_token: str | None = None

    def __iter__(self) -> Iterator[FakeGcsBlob]:
        return (FakeGcsBlob(self.objects, n) for kind, n in self.items if kind == "file")

    @property
    def pages(self) -> Iterator[Any]:
        chunk = self.items[self.start : self.start + self.limit]
        end = self.start + len(chunk)
        self.next_page_token = str(end) if end < len(self.items) else None
        blobs = [FakeGcsBlob(self.objects, n) for kind, n in chunk if kind == "file"]
        yield _GcsPage(blobs, {n for kind, n in chunk if kind == "folder"})


class _GcsPage(list):  # type: ignore[type-arg]
    def __init__(self, blobs: list[FakeGcsBlob], prefixes: set[str]) -> None:
        super().__init__(blobs)
        self.prefixes = prefixes


class FakeGcs:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.buckets: list[str] = []

    def list_blobs(self, bucket: str, prefix: str = "", delimiter: str | None = None, max_results: int | None = None,
                   page_token: str | None = None) -> FakeGcsListing:
        self.buckets.append(bucket)
        return FakeGcsListing(self.objects, prefix, delimiter, max_results, page_token)

    def bucket(self, name: str) -> Any:
        self.buckets.append(name)
        objects = self.objects
        return SimpleNamespace(
            get_blob=lambda key: FakeGcsBlob(objects, key) if key in objects else None,
            blob=lambda key: FakeGcsBlob(objects, key),
        )


class FakeAzurePages:
    def __init__(self, items: list[Any], limit: int, token: str | None) -> None:
        self.items, self.limit, self.start = items, limit, int(token or 0)
        self.continuation_token: str | None = None

    def __iter__(self) -> Iterator[list[Any]]:
        return self

    def __next__(self) -> list[Any]:
        chunk = self.items[self.start : self.start + self.limit]
        end = self.start + len(chunk)
        self.continuation_token = str(end) if end < len(self.items) else None
        return chunk


class FakeAzureContainer:
    """A ``ContainerClient``: ``walk_blobs`` pages ``BlobPrefix`` (a name, no size) and blob properties."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def _blob(self, name: str) -> Any:
        return SimpleNamespace(name=name, size=len(self.objects[name]), last_modified=None)

    def walk_blobs(self, name_starts_with: str, delimiter: str, results_per_page: int) -> Any:
        items = [
            SimpleNamespace(name=n, prefix=n) if kind == "folder" else self._blob(n)
            for kind, n in _delimited(self.objects, name_starts_with, delimiter)
        ]
        return SimpleNamespace(by_page=lambda continuation_token: FakeAzurePages(items, results_per_page, continuation_token))

    def list_blobs(self, name_starts_with: str) -> list[Any]:
        return [self._blob(n) for n in sorted(self.objects) if n.startswith(name_starts_with)]

    def get_blob_client(self, name: str) -> Any:
        return SimpleNamespace(
            exists=lambda: name in self.objects, get_blob_properties=lambda: self._blob(name)
        )

    def download_blob(self, name: str) -> Any:
        data = self.objects[name]
        return SimpleNamespace(chunks=lambda: iter([data[:2], data[2:]]))


@pytest.mark.parametrize("kind", ["gcs", "azure"])
def test_gcs_and_azure_sources_list_pages_walk_and_read(kind: str, tmp_path: Path) -> None:
    from backend.core.features.data_sources.storage_browser import AzureSource, GcsSource

    source = GcsSource(FakeGcs(dict(LAYOUT)), "bucket", "data") if kind == "gcs" else AzureSource(FakeAzureContainer(dict(LAYOUT)), "/data/")
    entries, cursor = source.children("", None, 2)
    assert [(e.kind, e.name, e.path) for e in entries] == [("folder", "train", "train"), ("file", "labels.csv", "labels.csv")]
    rest, last = source.children("", cursor, 2)
    assert cursor is not None and [e.path for e in rest] == ["notes.txt"] and last is None
    assert rest[0].size == 5
    inner, _ = source.children("train", None, 10)
    assert [(e.kind, e.path) for e in inner] == [("folder", "train/circle"), ("folder", "train/square")]
    assert sorted(source.walk("")) == [("labels.csv", 18), ("notes.txt", 5), ("train/circle/a.png", 3), ("train/square/b.png", 4)]
    assert list(source.walk("train/square/b.png")) == [("train/square/b.png", 4)]
    seen: list[int] = []
    assert source.read("train/square/b.png", tmp_path / "b.png", seen.append) == 4
    assert (tmp_path / "b.png").read_bytes() == b"BBBB" and sum(seen) == 4


def test_a_gcs_connection_imports_into_a_dataset_with_its_layout(env: dict[str, Any]) -> None:
    from backend.core.features.data_sources.storage_browser import GcsSource

    cid = _add_connection("gcs", "gs://bucket/data", "GCS_KEY")
    env["secrets"]["GCS_KEY"] = '{"type": "service_account"}'
    env["sources"]["gs://bucket/data"] = GcsSource(FakeGcs(dict(LAYOUT)), "bucket", "data")
    listed = env["client"].get(f"{URL}/connections").json()
    assert next(c for c in listed if c["id"] == cid)["browsable"] is True
    record = _import(env, cid, paths=["train", "labels.csv"], name="from-gcs")
    assert record["status"] == "completed", record
    meta = env["datasets"].get(record["metrics"]["dataset_id"])
    files = sorted(p.relative_to(meta["path"]).as_posix() for p in Path(meta["path"]).rglob("*") if p.is_file())
    assert files == ["labels.csv", "train/circle/a.png", "train/square/b.png"]
    assert env["reads"][-1] == ("gs://bucket/data", '{"type": "service_account"}')


def test_gcs_and_azure_without_their_sdk_or_secret_say_so(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.data_sources import connections, storage_browser
    from backend.core.features.data_sources.models import DataSourceError, ProviderUnavailableError

    def missing(credentials: str | None) -> Any:
        raise ImportError("no google.cloud")

    monkeypatch.setattr(connections, "gcs_client", missing)
    with pytest.raises(ProviderUnavailableError, match="google-cloud-storage package is not installed"):
        storage_browser.make_source("gcs", "gs://bucket/data")
    with pytest.raises(DataSourceError, match="connection string"):
        storage_browser.make_source("azure", "az://container/data", None)
