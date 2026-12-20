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
from backend.core.features.data_sources import DataSourceService, get_data_source_store, reset_data_source_store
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
                "cardData": {"license": "cc-by-4.0"},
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
    app = FastAPI()

    @app.middleware("http")
    async def project(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(data_source_routes.router, prefix="/api/v1")
    with TestClient(app) as client, local_orchestrator(client, monkeypatch, datasets) as harness:
        async def secret_check(project_id: str, name: str) -> bool:
            return name in secrets

        service = DataSourceService(get_data_source_store(), datasets, harness.jobs, http, read_secret, secret_check)
        app.dependency_overrides[get_data_source_service] = lambda: service
        yield {
            "client": client,
            "fake": fake,
            "harness": harness,
            "records": harness.records,
            "datasets": datasets,
            "tmp": tmp_path,
            "secrets": secrets,
        }
    asyncio.run(reset_data_source_store())


def _wait(env: dict[str, Any], job_id: str) -> dict[str, Any]:
    """The import job's record once its run ended (it runs on the orchestrator, ISS-0200)."""
    harness: Harness = env["harness"]
    return harness.wait(job_id)


def test_providers_say_what_is_built(env: dict[str, Any]) -> None:
    providers = {p["id"]: p for p in env["client"].get(f"{URL}/providers").json()}
    assert providers["huggingface"]["status"] == "available" and providers["huggingface"]["sort_options"]
    assert providers["kaggle"]["status"] == "coming_soon" and providers["kaggle"]["note"]
    assert providers["s3"]["kind"] == "storage" and providers["gcs"]["status"] == "coming_soon"
    assert env["client"].get(f"{URL}/kaggle/search", params={"q": "x"}).status_code == 501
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


def test_a_gated_import_reads_its_token_from_the_secret_store(env: dict[str, Any]) -> None:
    refused = env["client"].post(f"{URL}/huggingface/imports", json={"ref": REF, "splits": [], "token_secret": "hf"})
    assert refused.status_code == 422 and "token cannot be read" in refused.text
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
    asyncio.run(store.add_connection("default", "gcs", "gs://bucket", "read_only", None, "asha"))
    listed = env["client"].get(f"{URL}/connections").json()
    assert [(c["provider_id"], c["status"]) for c in listed] == [
        ("local", "connected"),
        ("local", "error"),
        ("s3", "error"),
        ("gcs", "error"),
    ]
    assert listed[0]["status_note"] == "local folder" and "cannot be read" in listed[2]["detail"]
    assert env["client"].get(f"{URL}/connections", headers={"X-Project-Id": "other"}).json() == []


def test_connections_can_be_added_edited_and_removed(env: dict[str, Any]) -> None:
    client, folder = env["client"], env["tmp"] / "raw"
    folder.mkdir()
    env["secrets"]["S3_KEYS"] = "AKIA:topsecretvalue"

    made = client.post(f"{URL}/connections", json={"provider_id": "local", "uri": str(folder), "access": "read_write"})
    assert made.status_code == 201, made.text
    assert made.json()["status"] == "connected" and made.json()["secret_name"] is None
    cid = made.json()["id"]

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

    assert post(provider_id="gcs", uri="gs://b").status_code == 422  # listed but not built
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
    assert [o["value"] for o in fields["provider_id"]["options"]] == ["s3", "local"]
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
