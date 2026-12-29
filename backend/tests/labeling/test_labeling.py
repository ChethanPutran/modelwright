"""Labeling (d21 "Labeling", D22 §3.2): tasks over real datasets in a temporary store, two labelers, Cohen's kappa,
the queue, exports, suggestions from a trained model and saving the labels as a new dataset version."""

from __future__ import annotations

import asyncio
import copy
import csv
import io
import json
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from api.data_jobs_harness import Harness, local_orchestrator
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from modelwright_labeling import agreement
from PIL import Image

from backend.api.routes import labeling as labeling_routes
from backend.core.engines.datasets import explorer
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.labeling import reset_labeling_store
from backend.core.platform.config import settings
from backend.core.tenancy.identity.store import Principal
from backend.dependencies.data import get_data_jobs, get_dataset_store

URL = "/api/v1/labeling-tasks"
CLASSES = ["cat", "dog", "bird"]


def _image_folder(folder: Path, count: int = 6) -> Path:
    rng = np.random.default_rng(3)
    for i in range(count):
        cls = "red" if i % 2 == 0 else "blue"
        (folder / cls).mkdir(parents=True, exist_ok=True)
        arr = rng.integers(0, 60, size=(16, 20, 3), dtype=np.uint8)
        arr[..., 0 if cls == "red" else 2] = 220
        Image.fromarray(arr).save(folder / cls / f"img{i}.png")
    return folder


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    asyncio.run(reset_labeling_store())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    store = DatasetStore(tmp_path / "uploads", 2**26)
    app = FastAPI()

    @app.middleware("http")
    async def caller(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        user = request.headers.get("X-User") or "asha"
        request.state.principal = Principal(subject=user, name=user.title(), role="admin", via="token", user_id=user)
        return await call_next(request)

    app.include_router(labeling_routes.router, prefix="/api/v1")
    app.dependency_overrides[get_dataset_store] = lambda: store
    with TestClient(app) as client, local_orchestrator(client, monkeypatch, store) as harness:
        app.dependency_overrides[get_data_jobs] = lambda: harness.jobs
        yield {"client": client, "store": store, "harness": harness, "tmp": tmp_path}
    asyncio.run(reset_labeling_store())


def _images_dataset(env: dict[str, Any], project: str = "default") -> dict[str, Any]:
    def build(folder: Path) -> Path:
        return _image_folder(folder / "pets")

    return env["store"].create("pets.zip", project, build)


def _table_dataset(env: dict[str, Any]) -> dict[str, Any]:
    def build(folder: Path) -> Path:
        path = folder / "reviews.csv"
        path.write_text("text,stars\ngreat,5\nawful,1\nfine,3\n", encoding="utf-8")
        return path

    return env["store"].create("reviews.csv", "default", build)


def _create(env: dict[str, Any], dataset: dict[str, Any], **extra: Any) -> Any:
    body = {
        "name": "pets-grading",
        "dataset_id": dataset["id"],
        "dataset_version": None,
        "task_label": "Animal",
        "classes": CLASSES,
        "tools": ["class", "box"],
        "queue_order": "sequential",
        "suggestion_model": None,
        **extra,
    }
    return env["client"].post(URL, json=body)


def _wait(env: dict[str, Any], job_id: str) -> dict[str, Any]:
    """The job's record once its run ended (labeling jobs run on the orchestrator, ISS-0200)."""
    harness: Harness = env["harness"]
    return harness.wait(job_id)


def _label(
    env: dict[str, Any], task_id: str, item_id: str, label: str, user: str, boxes: list[Any] | None = None
) -> Any:
    return env["client"].post(
        f"{URL}/{task_id}/items/{item_id}/annotations",
        json={"label": label, "boxes": boxes or []},
        headers={"X-User": user},
    )


def test_cohen_kappa_matches_the_textbook_value() -> None:
    # 50 items: both say yes on 20, both no on 15, A yes / B no on 5, A no / B yes on 10.
    a = ["yes"] * 20 + ["no"] * 15 + ["yes"] * 5 + ["no"] * 10
    b = ["yes"] * 20 + ["no"] * 15 + ["no"] * 5 + ["yes"] * 10
    kappa = agreement.cohen_kappa(a, b)
    assert kappa is not None and abs(kappa - 0.4) < 1e-9
    assert agreement.cohen_kappa(["x", "x"], ["x", "x"]) is None
    assert [agreement.rating(v) for v in (0.1, 0.5, 0.7, 0.9)] == ["poor", "fair", "good", "excellent"]
    assert agreement.resolve({"a": "x", "b": "y", "c": "x"}, "y", "majority") == "x"
    assert agreement.resolve({"a": "x", "b": "y"}, "y", "majority") is None
    assert agreement.resolve({"a": "x", "b": "y"}, "y", "first") == "y"
    assert agreement.resolve({"a": "x", "b": "y"}, "y", "exclude") is None


def test_a_task_lists_items_with_keys_and_serves_their_images(env: dict[str, Any]) -> None:
    dataset = _images_dataset(env)
    created = _create(env, dataset)
    assert created.status_code == 201, created.text
    task = created.json()
    assert task["total"] == 6 and task["labelled"] == 0 and task["dataset_version"] == "v1"
    assert [c["key"] for c in task["classes"]] == ["1", "2", "3"] and task["tool_keys"] == {"box": "B"}
    assert {f["value"] for f in task["export_formats"]} == {"label_studio", "csv", "coco"}
    assert task["agreement"] is None

    queue = env["client"].get(f"{URL}/{task['id']}/queue", params={"limit": 3}).json()
    assert [q["state"] for q in queue["items"]] == ["current", "pending", "pending"] and queue["next_cursor"] == "3"
    first = queue["items"][0]["item_id"]
    item = env["client"].get(f"{URL}/{task['id']}/items/{first}").json()
    assert (item["width"], item["height"]) == (20, 16) and item["suggestion"] is None and item["position"] == 1
    assert item["metadata"] == {"folder": "blue"} or item["metadata"] == {"folder": "red"}
    assert item["item_id"] == explorer.sample_id(f"{item['metadata']['folder']}/{item['file_name']}")

    image = env["client"].get(item["content_url"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    thumb = env["client"].get(f"{URL}/{task['id']}/items/{first}/content", params={"thumb": 16})
    assert thumb.status_code == 200 and Image.open(io.BytesIO(thumb.content)).size[0] <= 16

    assert env["client"].get(f"{URL}/lt_missing").status_code == 404
    assert env["client"].get(f"{URL}/{task['id']}", headers={"X-Project-Id": "other"}).status_code == 404
    assert env["client"].get(URL, headers={"X-Project-Id": "other"}).json() == []


def test_create_is_validated(env: dict[str, Any]) -> None:
    dataset = _images_dataset(env)
    assert _create(env, dataset, classes=["a", "a"]).status_code == 422
    assert _create(env, dataset, classes=[]).status_code == 422
    assert _create(env, dataset, tools=["box"]).status_code == 422
    assert _create(env, dataset, queue_order="uncertainty").status_code == 422
    assert _create(env, dataset, dataset_id="0123456789ab").status_code == 404
    assert _create(env, dataset, suggestion_model=str(env["tmp"] / "no-model")).status_code == 422
    other = _images_dataset(env, project="other")
    assert _create(env, other).status_code == 404


def test_two_labelers_agreement_disagreements_undo_and_skip(env: dict[str, Any]) -> None:
    task = _create(env, _images_dataset(env)).json()
    tid = task["id"]
    items = [q["item_id"] for q in env["client"].get(f"{URL}/{tid}/queue", params={"limit": 10}).json()["items"]]
    asha = ["cat", "dog", "cat", "bird", "dog", "cat"]
    ravi = ["cat", "dog", "dog", "bird", "dog", "cat"]
    for item, a, r in zip(items, asha, ravi, strict=True):
        assert _label(env, tid, item, a, "asha").status_code == 201
        assert _label(env, tid, item, r, "ravi").status_code == 201
    summary = env["client"].get(f"{URL}/{tid}").json()
    expected = agreement.cohen_kappa(asha, ravi)
    assert expected is not None
    assert summary["labelled"] == 6 and summary["disagreements"] == 1
    assert summary["agreement"]["value"] == round(expected, 4) and summary["agreement"]["metric"] == "cohen_kappa"
    assert {(lab["name"], lab["labelled"], lab["initials"]) for lab in summary["labelers"]} == {
        ("Asha", 6, "AS"),
        ("Ravi", 6, "RA"),
    }
    page = env["client"].get(f"{URL}/{tid}/disagreements").json()
    assert [d["item_id"] for d in page["items"]] == [items[2]]
    assert sorted((lab["user_name"], lab["label"]) for lab in page["items"][0]["labels"]) == [
        ("Asha", "cat"),
        ("Ravi", "dog"),
    ]

    # Relabelling replaces the labeler's earlier annotation; only its author can undo it.
    again = _label(env, tid, items[2], "dog", "asha").json()
    assert env["client"].get(f"{URL}/{tid}").json()["disagreements"] == 0
    assert env["client"].delete(f"{URL}/{tid}/annotations/{again['id']}", headers={"X-User": "ravi"}).status_code == 403
    assert env["client"].delete(f"{URL}/{tid}/annotations/{again['id']}", headers={"X-User": "asha"}).status_code == 204
    item = env["client"].get(f"{URL}/{tid}/items/{items[2]}").json()
    assert [a["user_name"] for a in item["annotations"]] == ["Ravi"]

    # A third labeler's queue: a skipped item moves to the end.
    assert env["client"].post(f"{URL}/{tid}/items/{items[0]}/skip", headers={"X-User": "mei"}).status_code == 204
    queue = env["client"].get(f"{URL}/{tid}/queue", params={"limit": 10}, headers={"X-User": "mei"}).json()["items"]
    assert queue[0]["item_id"] == items[1] and queue[0]["state"] == "current"
    assert queue[-1]["item_id"] == items[0] and queue[-1]["state"] == "skipped"
    # Asha's queue starts with the last items she labelled.
    asha_queue = env["client"].get(f"{URL}/{tid}/queue", params={"limit": 4}).json()["items"]
    assert [q["state"] for q in asha_queue] == ["labelled", "labelled", "current"]

    assert _label(env, tid, items[0], "fish", "asha").status_code == 422
    assert _label(env, tid, "s_missing", "cat", "asha").status_code == 404
    assert _label(env, tid, items[0], "cat", "asha", [{"x": 0, "y": 0, "w": 50, "h": 5}]).status_code == 422
    assert (
        _label(env, tid, items[0], "cat", "asha", [{"x": 2, "y": 3, "w": 5, "h": 4, "note": "ear"}]).status_code == 201
    )


def test_exports(env: dict[str, Any]) -> None:
    tid = _create(env, _images_dataset(env)).json()["id"]
    first = env["client"].get(f"{URL}/{tid}/queue").json()["items"][0]["item_id"]
    _label(env, tid, first, "dog", "asha", [{"x": 2, "y": 4, "w": 10, "h": 8, "note": "head"}])
    studio = env["client"].get(f"{URL}/{tid}/export", params={"format": "label_studio"})
    assert studio.status_code == 200 and "attachment" in studio.headers["content-disposition"]
    tasks = studio.json()
    assert len(tasks) == 1 and tasks[0]["annotations"][0]["result"][0]["value"]["choices"] == ["dog"]
    box = tasks[0]["annotations"][0]["result"][1]["value"]
    assert box["x"] == 10 and box["width"] == 50 and box["rectanglelabels"] == ["dog"]
    rows = list(csv.DictReader(io.StringIO(env["client"].get(f"{URL}/{tid}/export", params={"format": "csv"}).text)))
    assert rows[0]["label"] == "dog" and json.loads(rows[0]["boxes"])[0]["note"] == "head"
    coco = env["client"].get(f"{URL}/{tid}/export", params={"format": "coco"}).json()
    assert len(coco["images"]) == 6 and coco["annotations"][0]["bbox"] == [2, 4, 10, 8]
    assert [c["name"] for c in coco["categories"]] == CLASSES
    assert env["client"].get(f"{URL}/{tid}/export", params={"format": "xml"}).status_code == 422


def test_saving_labels_writes_the_next_dataset_version(env: dict[str, Any]) -> None:
    dataset = _images_dataset(env)
    tid = _create(env, dataset).json()["id"]
    assert (
        env["client"]
        .post(f"{URL}/{tid}/dataset-versions", json={"note": "x", "resolve_disagreements": "exclude"})
        .status_code
        == 422
    )
    items = [q["item_id"] for q in env["client"].get(f"{URL}/{tid}/queue").json()["items"]]
    _label(env, tid, items[0], "cat", "asha", [{"x": 1, "y": 1, "w": 4, "h": 4}])
    _label(env, tid, items[1], "dog", "asha")
    _label(env, tid, items[1], "bird", "ravi")  # a conflict: excluded
    accepted = env["client"].post(
        f"{URL}/{tid}/dataset-versions", json={"note": "first labels", "resolve_disagreements": "exclude"}
    )
    assert accepted.status_code == 202
    record = _wait(env, accepted.json()["job_id"])
    assert record["status"] == "completed", record
    assert record["metrics"]["items"] == 1 and record["metrics"]["excluded"] == 1
    new = env["store"].get(record["metrics"]["dataset_id"])
    assert record["metrics"]["dataset_version"] == "v2" and new["kind"] == "image_folder"
    files = sorted(str(p.relative_to(new["path"])) for p in Path(new["path"]).rglob("*") if p.is_file())
    assert len(files) == 2 and files[0] == "boxes.jsonl" and files[1].startswith("cat/")
    assert new["produced_by_labeling"]["task_id"] == tid

    majority = env["client"].post(f"{URL}/{tid}/dataset-versions", json={"note": "", "resolve_disagreements": "first"})
    record = _wait(env, majority.json()["job_id"])
    assert record["metrics"]["items"] == 2 and record["metrics"]["dataset_version"] == "v3"


def test_a_table_is_labelled_row_by_row(env: dict[str, Any]) -> None:
    dataset = _table_dataset(env)
    task = _create(env, dataset, classes=["positive", "negative"], tools=["class"]).json()
    assert task["total"] == 3 and {f["value"] for f in task["export_formats"]} == {"label_studio", "csv"}
    entry = env["client"].get(f"{URL}/{task['id']}/queue").json()["items"][0]
    assert entry["thumbnail_url"] is None  # a row has no picture (ISS-0668)
    first = entry["item_id"]
    item = env["client"].get(f"{URL}/{task['id']}/items/{first}").json()
    assert item["width"] is None and item["metadata"] == {"text": "great", "stars": "5"}
    row = env["client"].get(f"{URL}/{task['id']}/items/{first}/content")
    assert row.json() == {"text": "great", "stars": "5"}
    _label(env, task["id"], first, "positive", "asha")
    accepted = env["client"].post(
        f"{URL}/{task['id']}/dataset-versions", json={"note": "", "resolve_disagreements": "exclude"}
    )
    record = _wait(env, accepted.json()["job_id"])
    new = env["store"].get(record["metrics"]["dataset_id"])
    assert Path(new["path"]).read_text(encoding="utf-8").splitlines() == ["text,stars,label", "great,5,positive"]


def test_random_order_is_a_stable_shuffle(env: dict[str, Any]) -> None:
    task = _create(env, _images_dataset(env), queue_order="random").json()
    first = [q["item_id"] for q in env["client"].get(f"{URL}/{task['id']}/queue", params={"limit": 6}).json()["items"]]
    again = [q["item_id"] for q in env["client"].get(f"{URL}/{task['id']}/queue", params={"limit": 6}).json()["items"]]
    assert first == again and len(set(first)) == 6


def test_a_suggestion_model_scores_items_and_orders_the_queue_by_uncertainty(env: dict[str, Any]) -> None:
    from backend.core.engines.model_studio.templates import get_template
    from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph

    found = get_template("small_resnet_cnn")
    assert found is not None
    package = copy.deepcopy(found["package"])
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = 2
    images = _image_folder(env["tmp"] / "train")
    model = env["tmp"] / "models" / "pets"
    train_graph(
        GraphTrainingParams(
            package=package, dataset_path=str(images), output_dir=str(model), batch_size=4, num_epochs=1
        )
    )
    dataset = _images_dataset(env)
    created = _create(env, dataset, queue_order="uncertainty", suggestion_model=str(model), classes=["red", "blue"])
    assert created.status_code == 201, created.text
    tid = created.json()["id"]
    jobs = env["harness"].job_ids("labeling_suggestions")
    record = _wait(env, jobs[0])
    assert record["status"] == "completed" and record["metrics"]["items"] == 6
    queue = env["client"].get(f"{URL}/{tid}/queue", params={"limit": 6}).json()["items"]
    confidences = [q["model_confidence"] for q in queue]
    assert all(c is not None for c in confidences) and confidences == sorted(confidences)
    item = env["client"].get(f"{URL}/{tid}/items/{queue[0]['item_id']}").json()
    suggestion = item["suggestion"]
    assert suggestion["label"] in {"red", "blue"} and len(suggestion["scores"]) == 2
    assert abs(sum(s["score"] for s in suggestion["scores"]) - 1.0) < 1e-3


def test_a_task_is_deleted_with_its_items_and_annotations(env: dict[str, Any]) -> None:
    task = _create(env, _images_dataset(env)).json()
    tid = task["id"]
    item = env["client"].get(f"{URL}/{tid}/queue", params={"limit": 1}).json()["items"][0]["item_id"]
    assert _label(env, tid, item, "cat", "asha").status_code == 201
    assert env["client"].delete(f"{URL}/{tid}", headers={"X-Project-Id": "p_other"}).status_code == 404
    assert env["client"].delete(f"{URL}/{tid}").status_code == 204
    assert env["client"].get(f"{URL}/{tid}").status_code == 404
    assert env["client"].get(URL).json() == []
    again = _create(env, _images_dataset(env)).json()  # the store is usable afterwards
    assert env["client"].get(f"{URL}/{again['id']}").json()["labelled"] == 0


def test_a_task_can_be_renamed_and_given_more_classes(env: dict[str, Any]) -> None:
    task = _create(env, _images_dataset(env)).json()
    tid, client = task["id"], env["client"]
    item = client.get(f"{URL}/{tid}/queue", params={"limit": 1}).json()["items"][0]["item_id"]
    assert _label(env, tid, item, "cat", "asha").status_code == 201

    edited = client.patch(
        f"{URL}/{tid}", json={"name": "pets v2", "task_label": "Which pet?", "classes": [*CLASSES, "fish"]}
    )
    assert edited.status_code == 200, edited.text
    body = edited.json()
    assert body["name"] == "pets v2" and body["task_label"] == "Which pet?" and body["labelled"] == 1
    assert [c["name"] for c in body["classes"]] == [*CLASSES, "fish"]
    assert [c["key"] for c in body["classes"]] == ["1", "2", "3", "4"]
    assert client.get(f"{URL}/{tid}").json()["name"] == "pets v2"
    assert _label(env, tid, item, "fish", "ravi").status_code == 201  # the new class can be used

    only_name = client.patch(f"{URL}/{tid}", json={"name": "pets v3"}).json()
    assert only_name["name"] == "pets v3" and len(only_name["classes"]) == 4


def test_editing_a_task_refuses_changes_that_would_change_annotations(env: dict[str, Any]) -> None:
    tid = _create(env, _images_dataset(env)).json()["id"]
    client = env["client"]
    assert client.patch(f"{URL}/{tid}", json={"classes": ["dog", "cat", "bird"]}).status_code == 422  # reordered
    assert client.patch(f"{URL}/{tid}", json={"classes": ["cat", "dog"]}).status_code == 422  # a class removed
    assert client.patch(f"{URL}/{tid}", json={"classes": [*CLASSES, "cat"]}).status_code == 422  # duplicate
    assert client.patch(f"{URL}/{tid}", json={"name": "  "}).status_code == 422
    assert client.patch(f"{URL}/lt_nope", json={"name": "x"}).status_code == 404
    assert client.patch(f"{URL}/{tid}", json={"name": "x"}, headers={"X-Project-Id": "p_other"}).status_code == 404
    assert [c["name"] for c in client.get(f"{URL}/{tid}").json()["classes"]] == CLASSES
    form = client.get(f"{URL}/forms/edit").json()
    assert [f["key"] for f in form["fields"]] == ["name", "task_label", "classes"]


def test_deleting_a_task_stops_its_suggestions_job_first(env: dict[str, Any]) -> None:
    from modelwright_labeling.service import LabelingService, suggestions_job_id

    from backend.core.features.labeling.store import get_labeling_store

    tid = _create(env, _images_dataset(env)).json()["id"]
    stopped: list[str] = []

    class Jobs:
        async def stop_data_job(self, job_id: str) -> bool:
            stopped.append(job_id)
            return True

    service = LabelingService(get_labeling_store(), env["store"], Jobs())  # type: ignore[arg-type]
    portal = env["client"].portal
    assert portal is not None
    portal.call(service.delete, "default", tid)
    assert stopped == [suggestions_job_id(tid)]
    assert env["client"].get(f"{URL}/{tid}").status_code == 404
    # An unknown task is a 404 before anything is stopped.
    with pytest.raises(Exception, match="No labeling task"):
        portal.call(service.delete, "default", "lt_nope")
    assert stopped == [suggestions_job_id(tid)]
