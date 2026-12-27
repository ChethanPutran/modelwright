"""The ``modelwright`` SDK and the ``mw`` command against the real FastAPI app (in process, no network)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from modelwright import Client, ModelwrightError, Pipeline, cli

from backend.core.features.workspace.definitions import python_code
from backend.core.features.workspace.store import reset_workspace_store
from backend.core.platform.config import settings
from backend.core.tenancy.audit.store import reset_audit_store
from backend.core.tenancy.identity import store as identity
from backend.dependencies import controller
from backend.main import app


@pytest.fixture
def http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for reset in (identity.reset_identity_store, reset_audit_store, reset_workspace_store):
        asyncio.run(reset())
    monkeypatch.setattr(settings, "RUN_STORE_URL", f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setattr(settings, "API_TOKENS", "")
    monkeypatch.setattr(settings, "OIDC_ISSUER", "")
    with TestClient(app) as started:  # the lifespan starts the orchestrator and its run store
        yield started
    controller._orchestrator = None  # bound to this test's event loop: the next test builds its own
    for reset in (identity.reset_identity_store, reset_audit_store, reset_workspace_store):
        asyncio.run(reset())


@pytest.fixture
def client(http: TestClient) -> Client:
    return Client(base_url="http://testserver/api/v1", http=http)


def _pipeline() -> Pipeline:
    return (
        Pipeline("demo")
        .add_step("prep", "preprocessing", name="Prepare", settings={"dataset_path": "data/x.csv"})
        .add_step("tok", "tokenization", depends_on=["prep"])
    )


def test_pipeline_builds_the_document_and_run_request() -> None:
    pipeline = _pipeline()
    assert pipeline.document()["edges"] == [{"source": "prep", "target": "tok"}]
    body = pipeline.run_request()["config"]["pipeline_json"]
    assert body["nodes"][0] == {
        "id": "prep",
        "type": "preprocessing",
        "name": "Prepare",
        "config": {"dataset_path": "data/x.csv"},
    }
    with pytest.raises(ValueError):
        pipeline.add_step("prep", "training")
    with pytest.raises(ValueError):
        Pipeline("x").add_step("a", "training", depends_on=["ghost"]).document()


def test_client_saves_lists_and_renders_code_for_a_pipeline(client: Client) -> None:
    saved = client.pipelines.save(_pipeline())
    assert saved["name"] == "demo" and saved["revision"] == 1
    assert [p["id"] for p in client.pipelines.list()] == [saved["id"]]
    assert client.pipelines.find("demo")["id"] == saved["id"]
    python = client.pipelines.code("demo", "python")
    assert "Pipeline('demo')" in python and "depends_on=['prep']" in python
    assert "type: preprocessing" in client.pipelines.code(saved["id"], "yaml")
    with pytest.raises(ModelwrightError) as excinfo:
        client.pipelines.find("nope")
    assert excinfo.value.status_code == 404


def test_generated_code_rebuilds_the_same_pipeline(client: Client) -> None:
    original = _pipeline()
    client.pipelines.save(original)
    text = client.pipelines.code("demo", "python")
    started: list[Pipeline] = []

    class Recorder:
        def __init__(self) -> None:
            self.pipelines = self
            self.runs = self

        def run(self, pipeline: Pipeline) -> dict[str, Any]:
            started.append(pipeline)
            return {"execution_id": "e1"}

        def wait(self, execution_id: str) -> dict[str, Any]:
            return {"status": "completed"}

    namespace: dict[str, Any] = {}
    import modelwright

    exec(text.replace("Client()", "Recorder()"), {**vars(modelwright), "Recorder": Recorder}, namespace)
    assert started[0].document()["edges"] == original.document()["edges"]
    assert started[0].run_request() == original.run_request()


def test_python_code_leaves_out_draft_steps() -> None:
    document = {
        "nodes": [{"id": "a", "type": "training", "settings": {}}, {"id": "b", "type": "x", "draft": True}],
        "edges": [],
    }
    text = python_code("p", document)
    assert "add_step('a', 'training')" in text and "'b'" not in text


def test_runs_projects_and_lists_go_through_the_api(client: Client, http: TestClient) -> None:
    assert client.runs.list() == []
    assert client.datasets.list() == [] and client.models.list() == [] and client.deployments.list() == []
    with pytest.raises(ModelwrightError):
        client.runs.get("00000000-0000-4000-8000-000000000000")
    with pytest.raises(ModelwrightError) as missing:  # ISS-0483
        client.runs.logs("00000000-0000-4000-8000-000000000000")
    assert missing.value.status_code == 404
    project = http.post("/api/v1/projects", json={"name": "Other"}).json()
    other = Client(base_url="http://testserver/api/v1", project_id=project["id"], http=http)
    client.pipelines.save(_pipeline())
    assert other.pipelines.list() == []


def test_runs_detail_failure_metrics_and_logs_of_a_stored_run(client: Client, http: TestClient) -> None:
    definition = {
        "name": "demo",
        "nodes": [
            {"id": "prep", "type": "preprocessing", "name": "Prepare", "config": {}},
            {"id": "tok", "type": "tokenization", "name": "Tokenize", "config": {}},
        ],
    }
    assert http.portal is not None
    refuse = controller.get_orchestrator().record_refused_run  # a failed run without starting anything
    run_id = str(http.portal.call(refuse, definition, "Prepare has no dataset_path", "default"))
    status = client.runs.wait(run_id, timeout=5)  # not in the server's memory: read from the run history (ISS-0603)
    assert status["status"] == "failed" and status["progress"] == 0
    detail = client.runs.detail(run_id)
    assert detail["status"] == "failed" and [s["status"] for s in detail["steps"]] == ["failed", "pending"]
    assert "no dataset_path" in client.runs.failure(run_id)["message"]
    assert client.runs.metrics(run_id) == {}
    assert len(client.runs.logs(run_id)["logs"]) == 1
    assert client.runs.logs(run_id, node_id="tok")["logs"] == []  # it logged nothing: not a server error


def test_pipelines_matches_returns_every_pipeline_of_a_name(client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = client.pipelines.save(_pipeline()), client.pipelines.save(_pipeline())
    assert {p["id"] for p in client.pipelines.matches("demo")} == {first["id"], second["id"]}
    assert [p["id"] for p in client.pipelines.matches(first["id"])] == [first["id"]]
    sent: list[tuple[str, str, Any]] = []

    def record(method: str, path: str, **kwargs: Any) -> dict[str, str]:
        sent.append((method, path, kwargs.get("json")))
        return {"execution_id": "e1"}

    monkeypatch.setattr(client, "request", record)
    assert client.pipelines.run_saved(first["id"]) == {"execution_id": "e1"}
    client.models.get("a/b")
    assert sent == [
        ("POST", "/pipelines/execute", {"config": {}, "pipeline_id": first["id"]}),
        ("GET", "/models/a%2Fb", None),
    ]


def test_mw_cli_lists_status_and_reports_errors(client: Client, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["models"], client) == 0
    assert "(none)" in capsys.readouterr().out
    assert cli.main(["status"], client) == 0
    assert cli.main(["datasets", "--json"], client) == 0
    assert capsys.readouterr().out.strip().endswith("[]")
    assert cli.main(["run", "missing-pipeline"], client) == 2
    assert "No saved pipeline" in capsys.readouterr().err


def test_mw_logs_prints_the_tail(
    client: Client, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake(method: str, path: str, **kwargs: Any) -> Any:
        calls.append((path, kwargs["params"]))
        return {"logs": ["step one", "step two"], "tail": 2}

    monkeypatch.setattr(client, "request", fake)
    assert cli.main(["logs", "e1", "--tail", "2", "--node", "train"], client) == 0
    assert capsys.readouterr().out.splitlines() == ["step one", "step two"]
    assert calls == [("/pipelines/executions/e1/logs", {"tail": 2, "node_id": "train"})]


def test_mw_run_starts_a_saved_pipeline_without_waiting(
    client: Client, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client.pipelines.save(_pipeline())
    seen: list[dict[str, Any]] = []

    def fake_execute(method: str, path: str, **kwargs: Any) -> Any:
        if path == "/pipelines/execute":
            seen.append(kwargs["json"])
            return {"execution_id": "e-123"}
        return real(method, path, **kwargs)

    real = client.request
    monkeypatch.setattr(client, "request", fake_execute)
    assert cli.main(["run", "demo", "--no-wait"], client) == 0
    assert "Started run e-123" in capsys.readouterr().out
    assert seen and seen[0]["pipeline_id"] and seen[0]["config"] == {}
