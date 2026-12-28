"""The Datasets and Dataset Explorer routes (d21) over real uploads in a temporary store."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from first_party_plugins import use
from PIL import Image

from backend.api.routes import datasets as dataset_routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.store import DatasetStore


def _png(colour: tuple[int, int, int], size: tuple[int, int]) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, format="PNG")
    return out.getvalue()


def _image_zip(extra: bool) -> bytes:
    """An image folder: 3 'cat' images (two byte-identical), 1 'dog', and with ``extra`` a second dog and a broken
    file."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("pets/cat/a.png", _png((255, 255, 255), (40, 20)))
        archive.writestr("pets/cat/b.png", _png((255, 255, 255), (40, 20)))
        archive.writestr("pets/cat/c.png", _png((0, 0, 0), (30, 30)))
        archive.writestr("pets/dog/d.png", _png((128, 128, 128), (20, 10)))
        if extra:
            archive.writestr("pets/dog/e.png", _png((10, 10, 10), (16, 16)))
            archive.writestr("pets/dog/broken.png", b"not a png")
    return out.getvalue()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(dataset_routes, "_controller", DatasetController(DatasetStore(tmp_path / "uploads", 2**22)))
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(dataset_routes.router, prefix="/api/v1")
    with TestClient(app) as test_client:
        yield test_client


def _upload(client: TestClient, name: str, content: bytes, project: str = "default") -> str:
    response = client.post(
        "/api/v1/datasets/upload", files={"file": (name, io.BytesIO(content))}, headers={"X-Project-Id": project}
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def _get(client: TestClient, path: str, **params: Any) -> Any:
    return client.get(f"/api/v1/datasets/{path}", params=params)


def test_an_image_folder_has_classes_versions_and_image_statistics(client: TestClient) -> None:
    v1 = _upload(client, "pets.zip", _image_zip(extra=False))
    _upload(client, "pets.zip", _image_zip(extra=True))
    summary = _get(client, v1).json()
    assert summary["modality"] == "image" and summary["item_count"] == 4 and summary["class_count"] == 2
    assert summary["current_version"] == "v2" and summary["produced_by"] is None

    versions = _get(client, f"{v1}/versions").json()
    assert [(v["version"], v["is_current"], v["parent_version"]) for v in versions] == [
        ("v2", True, "v1"),
        ("v1", False, None),
    ]
    assert versions[0]["item_count"] == 6 and len(versions[0]["sha256"]) == 64

    stats = _get(client, f"{v1}/statistics").json()
    assert stats["version"] == "v1" and [(c["name"], c["count"]) for c in stats["classes"]] == [("cat", 3), ("dog", 1)]
    assert stats["imbalance_ratio"] == 3.0 and stats["warnings"] == []
    assert stats["image"] == {
        "median_width": 35,
        "median_height": 20,
        "min_width": 20,
        "min_height": 10,
        "channels": "RGB",
    }
    assert {h["id"] for h in stats["histograms"]} == {"longest_side", "brightness"}
    assert sum(b["count"] for b in stats["histograms"][1]["bins"]) == 4
    assert _get(client, f"{v1}/statistics", version="v2").json()["version"] == "v2"
    assert _get(client, f"{v1}/statistics", version="v9").status_code == 404


def test_quality_checks_find_identical_and_unreadable_images(client: TestClient) -> None:
    dataset = _upload(client, "pets.zip", _image_zip(extra=True))
    checks = {c["id"]: c for c in _get(client, f"{dataset}/quality").json()}
    assert checks["exact_duplicates"]["count"] == 1 and checks["exact_duplicates"]["status"] == "review"
    assert checks["unreadable_files"]["count"] == 1 and checks["missing_labels"]["count"] == 0
    duplicates = _get(client, f"{dataset}/quality/exact_duplicates/items").json()["items"]
    assert duplicates[0]["path"] == "cat/b.png" and duplicates[0]["note"] == "same bytes as cat/a.png"
    broken = _get(client, f"{dataset}/quality/unreadable_files/items").json()["items"]
    assert [b["path"] for b in broken] == ["dog/broken.png"]
    assert _get(client, f"{dataset}/quality/missing_labels/items").status_code == 404


def test_samples_page_filter_and_serve_bytes_and_thumbnails(client: TestClient) -> None:
    dataset = _upload(client, "pets.zip", _image_zip(extra=False))
    first = _get(client, f"{dataset}/samples", limit=3).json()
    assert len(first["items"]) == 3 and first["next_cursor"] == "3"
    rest = _get(client, f"{dataset}/samples", limit=3, cursor=first["next_cursor"]).json()
    assert len(rest["items"]) == 1 and rest["next_cursor"] is None
    dogs = _get(client, f"{dataset}/samples", label="dog").json()["items"]
    assert [d["path"] for d in dogs] == ["dog/d.png"] and dogs[0]["label"] == "dog"

    original = client.get(dogs[0]["content_url"])
    assert original.status_code == 200 and Image.open(io.BytesIO(original.content)).size == (20, 10)
    small = client.get(dogs[0]["content_url"], params={"thumb": 8})
    assert small.headers["content-type"] == "image/png" and max(Image.open(io.BytesIO(small.content)).size) == 8
    assert _get(client, f"{dataset}/samples/s_000000000000/content").status_code == 404
    assert _get(client, f"{dataset}/samples", cursor="x").status_code == 422


def test_videos_have_classes_and_moving_thumbnails(client: TestClient) -> None:
    use("modelwright-video")
    from modelwright_video.data_balls import CLIPS_PER_MOTION, moving_balls_zip

    dataset = _upload(client, *moving_balls_zip())
    summary = _get(client, dataset).json()
    assert (summary["kind"], summary["modality"], summary["class_count"]) == ("video_folder", "video", 4)
    assert summary["item_count"] == 4 * CLIPS_PER_MOTION
    assert [c["name"] for c in _get(client, f"{dataset}/statistics").json()["classes"]] == ["down", "left", "right", "up"]
    [clip] = _get(client, f"{dataset}/samples", label="left", limit=1).json()["items"]
    small = client.get(clip["content_url"], params={"thumb": 32})
    loop = Image.open(io.BytesIO(small.content))
    assert small.headers["content-type"] == "image/webp" and max(loop.size) == 32
    assert loop.n_frames == 8 and loop.info["loop"] == 0


def test_a_broken_video_has_no_thumbnail(client: TestClient) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a/x.mp4", b"not a video")
        archive.writestr("b/y.mp4", b"not a video")
    dataset = _upload(client, "broken.zip", buffer.getvalue())
    [clip] = _get(client, f"{dataset}/samples", label="a").json()["items"]
    assert client.get(clip["content_url"], params={"thumb": 32}).status_code == 404


def test_version_diff_counts_files_and_records_and_columns(client: TestClient) -> None:
    images = _upload(client, "pets.zip", _image_zip(extra=False))
    _upload(client, "pets.zip", _image_zip(extra=True))
    diff = _get(client, f"{images}/versions/v2/diff").json()
    assert (diff["from_version"], diff["to_version"]) == ("v1", "v2")
    assert (diff["rows_added"], diff["rows_removed"], diff["rows_changed"]) == (2, 0, 0)
    assert _get(client, f"{images}/versions/v1/diff").status_code == 404  # no parent

    table = _upload(client, "scores.csv", b"id,score\n1,0.5\n2,0.7\n")
    _upload(client, "scores.csv", b"id,score,camera\n1,0.5,a\n3,0.9,b\n")
    table_diff = _get(client, f"{table}/versions/v2/diff", against="v1").json()
    assert (table_diff["rows_added"], table_diff["rows_removed"]) == (2, 2)
    assert table_diff["schema_changes"] == [{"change": "added", "column": "camera", "type": "string"}]
    assert _get(client, table).json()["item_count"] == 2


def test_datasets_of_another_project_are_not_found(client: TestClient) -> None:
    other = _upload(client, "pets.zip", _image_zip(extra=False), project="p_other")
    for path in ("", "/statistics", "/quality", "/versions", "/samples", "/versions/v1/diff"):
        assert _get(client, f"{other}{path}").status_code == 404, path
    assert client.get(f"/api/v1/datasets/{other}", headers={"X-Project-Id": "p_other"}).status_code == 200
    assert _get(client, "0123456789ab").status_code == 404
