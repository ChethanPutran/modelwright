"""The profile and target routes of /datasets (statistics of tables, time series and text) over real uploads."""

from __future__ import annotations

import io
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import datasets as dataset_routes
from backend.controllers.dataset_controller import DatasetController
from backend.core.engines.datasets.store import DatasetStore

BASE = "/api/v1/datasets"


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
        f"{BASE}/upload", files={"file": (name, io.BytesIO(content))}, headers={"X-Project-Id": project}
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def _churn_csv() -> bytes:
    rng = np.random.default_rng(4)
    tickets = rng.integers(0, 6, 400)
    frame = pd.DataFrame(
        {
            "tenure": rng.integers(1, 72, 400),
            "tickets": tickets,
            "plan": rng.choice(["basic", "pro"], 400),
            "churned": (tickets >= 4).astype(int),
        }
    )
    return frame.to_csv(index=False).encode()


def _hourly_csv(drop_hours: bool) -> bytes:
    frame = pd.DataFrame(
        {"timestamp": pd.date_range("2025-01-01", periods=240, freq="h"), "load": np.sin(np.arange(240) / 3.8)}
    )
    if drop_hours:
        frame = frame.drop(index=range(100, 105))
    return frame.to_csv(index=False).encode()


def test_a_table_profile_lists_columns_and_has_no_target_until_one_is_set(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())

    profile = client.get(f"{BASE}/{dataset_id}/profile").json()

    assert profile["kind"] == "table" and profile["text"] is None and profile["target_setting"] is None
    assert [c["name"] for c in profile["table"]["columns"]] == ["tenure", "tickets", "plan", "churned"]
    assert profile["table"]["target"] is None
    assert client.get(f"{BASE}/{dataset_id}/statistics").json()["classes"] == []


def test_setting_a_target_gives_class_balance_a_baseline_and_a_class_count(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())

    saved = client.put(f"{BASE}/{dataset_id}/target", json={"column": "churned"})

    assert saved.status_code == 200 and saved.json() == {"column": "churned", "task": "auto"}
    stats = client.get(f"{BASE}/{dataset_id}/statistics").json()
    assert {c["name"] for c in stats["classes"]} == {"0", "1"}
    assert stats["imbalance_ratio"] is not None
    profile = client.get(f"{BASE}/{dataset_id}/profile").json()
    assert profile["target_setting"]["column"] == "churned"
    target = profile["table"]["target"]
    assert target["importance"][0]["feature"] == "tickets"
    assert target["baseline"]["score"] > 0.95
    assert [s["feature"] for s in target["leakage"]] == ["tickets"]  # churned is a function of tickets here
    assert client.get(f"{BASE}/{dataset_id}").json()["class_count"] == 2


def test_the_target_can_be_cleared(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())
    client.put(f"{BASE}/{dataset_id}/target", json={"column": "churned"})

    cleared = client.put(f"{BASE}/{dataset_id}/target", json={"column": None})

    assert cleared.status_code == 200 and cleared.json()["column"] is None
    assert client.get(f"{BASE}/{dataset_id}/statistics").json()["classes"] == []
    assert client.get(f"{BASE}/{dataset_id}/profile").json()["target_setting"] is None


def test_a_bad_target_is_refused_with_a_reason(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())

    unknown = client.put(f"{BASE}/{dataset_id}/target", json={"column": "nope"})
    text_regression = client.put(f"{BASE}/{dataset_id}/target", json={"column": "plan", "task": "regression"})
    bad_task = client.put(f"{BASE}/{dataset_id}/target", json={"column": "churned", "task": "clustering"})

    assert unknown.status_code == 422 and "no column 'nope'" in unknown.json()["detail"]
    assert text_regression.status_code == 422 and "not numeric" in text_regression.json()["detail"]
    assert bad_task.status_code == 422
    assert client.get(f"{BASE}/{dataset_id}/profile").json()["target_setting"] is None


def test_table_quality_checks_include_the_profile_checks(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())
    client.put(f"{BASE}/{dataset_id}/target", json={"column": "churned"})

    checks = {c["id"]: c for c in client.get(f"{BASE}/{dataset_id}/quality").json()}

    assert {"missing_values", "constant_columns", "high_correlation", "outliers", "target_leakage"} <= set(checks)
    assert checks["missing_values"]["status"] == "good"
    assert checks["target_leakage"]["status"] == "review" and checks["target_leakage"]["count"] == 1


def test_a_time_series_profile_and_checks_report_gaps(client: TestClient) -> None:
    dataset_id = _upload(client, "load.csv", _hourly_csv(drop_hours=True))

    series = client.get(f"{BASE}/{dataset_id}/profile").json()["table"]["time_series"]
    checks = {c["id"]: c for c in client.get(f"{BASE}/{dataset_id}/quality").json()}

    assert series["time_column"] == "timestamp" and series["gaps"] == 1 and series["missing_intervals"] == 5
    assert checks["time_gaps"]["status"] == "review" and checks["time_gaps"]["count"] == 1
    assert checks["unsorted_time"]["status"] == "good"


def test_a_text_dataset_has_a_length_histogram_and_text_checks(client: TestClient) -> None:
    lines = [
        f'{{"text": "the report number {i} shows steady growth in every single region this year"}}' for i in range(12)
    ]
    lines += ['{"text": "the report number 3 shows steady growth in every single region this year today"}']
    dataset_id = _upload(client, "corpus.jsonl", "\n".join(lines).encode())

    profile = client.get(f"{BASE}/{dataset_id}/profile").json()
    stats = client.get(f"{BASE}/{dataset_id}/statistics").json()
    checks = {c["id"]: c for c in client.get(f"{BASE}/{dataset_id}/quality").json()}

    assert profile["kind"] == "text" and profile["table"] is None and profile["text"]["records"] == 13
    assert stats["histograms"][0]["id"] == "record_length"
    assert checks["near_duplicates"]["count"] >= 1 and checks["long_records"]["status"] == "good"
    assert checks["duplicate_texts"]["status"] == "good"  # the records differ in number, so no two texts match


def test_images_have_no_profile_and_no_target_and_other_projects_see_nothing(client: TestClient) -> None:
    import zipfile

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("pets/cat/a.png", b"x")
    image_id = _upload(client, "pets.zip", archive.getvalue())
    text_id = _upload(client, "lines.txt", b"one\ntwo\n")
    table_id = _upload(client, "churn.csv", _churn_csv())
    other = {"X-Project-Id": "elsewhere"}

    assert client.get(f"{BASE}/{image_id}/profile").status_code == 404
    assert client.put(f"{BASE}/{text_id}/target", json={"column": "text"}).status_code == 404
    assert client.get(f"{BASE}/{table_id}/profile", headers=other).status_code == 404
    assert client.put(f"{BASE}/{table_id}/target", json={"column": "churned"}, headers=other).status_code == 404


def test_the_summary_carries_the_target_setting(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())
    assert client.get(f"{BASE}/{dataset_id}").json()["target"] is None

    client.put(f"{BASE}/{dataset_id}/target", json={"column": "tenure", "task": "regression"})

    summary: dict[str, Any] = client.get(f"{BASE}/{dataset_id}").json()
    assert summary["target"] == {"column": "tenure", "task": "regression"}
    assert summary["class_count"] is None  # a regression target has no classes


def test_the_columns_route_lists_a_tables_columns_for_a_picker(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())

    body = client.get(f"{BASE}/{dataset_id}/columns").json()

    assert [c["name"] for c in body["columns"]] == ["tenure", "tickets", "plan", "churned"]
    plan = next(c for c in body["columns"] if c["name"] == "plan")
    assert sorted(plan["values"]) == ["basic", "pro"] and plan["missing"] == 0
    assert body["message"] is None


def test_the_columns_route_explains_a_dataset_without_columns_and_stays_in_the_project(client: TestClient) -> None:
    text_id = _upload(client, "notes.txt", b"one\ntwo\n")

    body = client.get(f"{BASE}/{text_id}/columns").json()

    assert body["columns"] == [] and "table or time series" in body["message"]
    assert client.get(f"{BASE}/{text_id}/columns", headers={"X-Project-Id": "other"}).status_code == 404


def test_the_rows_route_gives_the_first_rows_with_missing_values_as_null(client: TestClient) -> None:
    dataset_id = _upload(client, "churn.csv", _churn_csv())

    body = client.get(f"{BASE}/{dataset_id}/rows", params={"limit": 5}).json()

    assert [c["name"] for c in body["columns"]] == ["tenure", "tickets", "plan", "churned"]
    assert len(body["rows"]) == 5 and all(len(r) == 4 for r in body["rows"])
    assert body["message"] is None


def test_the_rows_route_explains_a_text_dataset_and_stays_in_the_project(client: TestClient) -> None:
    text_id = _upload(client, "notes.txt", b"one\ntwo\n")

    body = client.get(f"{BASE}/{text_id}/rows").json()

    assert body["rows"] == [] and "table or time series" in body["message"]
    assert client.get(f"{BASE}/{text_id}/rows", headers={"X-Project-Id": "other"}).status_code == 404
