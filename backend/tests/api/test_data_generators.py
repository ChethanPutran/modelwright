"""The /data-generators routes (D25) over real stores in a temporary runtime folder: catalog, documents with
revisions, previews, runs (built here with the data-pipeline build), reports, and the generator step of a data
pipeline with its delete guard."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from backend.api.routes import data_generators as routes
from backend.api.routes import data_pipelines as pipeline_routes
from backend.core.engines.data_generation import GENERATOR_KINDS
from backend.core.engines.datasets.store import DatasetStore
from backend.core.features.data_generators import DataGeneratorService
from backend.core.features.data_pipelines import DataPipelineService, PreviewStore, build_dataset
from backend.core.features.data_pipelines.build import generation_cost
from backend.core.features.workspace import store as workspace_store
from backend.core.platform.config import settings
from backend.dependencies import data_generators as gen_deps
from backend.dependencies import data_pipelines as deps

API = "/api/v1/data-generators"


class FakeOrchestrator:
    def __init__(self) -> None:
        self.executions: list[dict[str, Any]] = []

    async def list_executions_with_history(
        self, limit: int = 20, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        return [e for e in self.executions if e["project_id"] == project_id][:limit]


class FakeController:
    """Records the build configs it was asked to start; ``run`` builds one as the job would."""

    def __init__(self, datasets: DatasetStore) -> None:
        self.started: list[Any] = []
        self.titles: list[str | None] = []
        self.orchestrator = FakeOrchestrator()
        self.datasets = datasets

    async def add_job(self, *, config: Any, user_id: str | None = None, title: str | None = None) -> dict[str, Any]:
        self.started.append(config)
        self.titles.append(title)
        return {"job_id": f"job-{len(self.started)}", "execution_id": f"ex-{len(self.started)}"}

    def run(self, index: int = -1) -> dict[str, Any]:
        config = self.started[index]
        execution_id = f"ex-{len(self.started) if index == -1 else index + 1}"
        result = build_dataset(
            config, execution_id=execution_id, datasets=self.datasets, control=lambda: None, report=lambda *a, **k: None
        )
        config.results = {k: result[k] for k in ("dataset_id", "dataset_name", "dataset_version", "rows")}
        if (cost := generation_cost(result["node_stats"])) is not None:  # as the data-pipeline handler does
            config.results["cost"] = cost
        self.orchestrator.executions.insert(
            0,
            {
                "execution_id": execution_id,
                "pipeline_id": config.pipeline_id,
                "project_id": config.project_id,
                "run_number": 1,
                "status": "completed",
                "started_at": "2026-12-22T10:00:00Z",
                "ended_at": "2026-12-22T10:00:05Z",
                "steps": [{"status": "completed", "progress": 100.0, "settings": config.model_dump(mode="json")}],
            },
        )
        return result


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, FakeController]]:
    asyncio.run(workspace_store.reset_workspace_store())
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    monkeypatch.setattr(settings, "RUN_STORE_URL", url)
    monkeypatch.setattr(settings, "RUNTIME_PATH", str(tmp_path))
    datasets = DatasetStore(tmp_path / "uploads", 2**24)
    previews = PreviewStore(url)
    definitions = workspace_store.get_workspace_store()
    service = DataGeneratorService(definitions, previews, datasets, tmp_path / "previews")
    pipelines = DataPipelineService(definitions, previews, datasets, tmp_path / "previews")
    controller = FakeController(datasets)
    app = FastAPI()

    @app.middleware("http")
    async def project_header(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.project_id = request.headers.get("X-Project-Id") or "default"
        return await call_next(request)

    app.include_router(routes.router, prefix="/api/v1")
    app.include_router(pipeline_routes.router, prefix="/api/v1")
    app.dependency_overrides[gen_deps.get_data_generator_service] = lambda: service
    app.dependency_overrides[deps.get_data_pipeline_service] = lambda: pipelines
    app.dependency_overrides[deps.get_data_pipeline_controller] = lambda: controller
    with TestClient(app) as client:
        yield client, controller
    asyncio.run(previews.close())
    asyncio.run(workspace_store.reset_workspace_store())


def _kind(client: TestClient, kind_id: str) -> dict[str, Any]:
    return next(k for k in client.get(f"{API}/kinds").json() if k["id"] == kind_id)


def _create(client: TestClient, kind_id: str, name: str = "churn", **settings_: Any) -> dict[str, Any]:
    document = _kind(client, kind_id)["default_document"]
    document["settings"].update(settings_)
    response = client.post(API, json={"name": name, "document": document})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def test_the_catalog_lists_kinds_with_defaults_and_coming_soon_ones(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = env
    unbuilt = replace(GENERATOR_KINDS["image.diffusion"], generate=None, disabled_note="needs diffusers")
    monkeypatch.setitem(GENERATOR_KINDS, "image.diffusion", unbuilt)  # as without the diffusion extra
    kinds = {k["id"]: k for k in client.get(f"{API}/kinds").json()}
    assert kinds["tabular.classification"]["available"] and kinds["tabular.classification"]["default_document"]
    assert not kinds["image.diffusion"]["available"] and kinds["image.diffusion"]["default_document"] is None
    assert kinds["tabular.fitted"]["available"] and kinds["tabular.fitted"]["fits_model"] and not kinds["tabular.fitted"]["calls_model"]
    assert kinds["text.llm"]["calls_model"] and kinds["text.llm"]["warning"]
    schema = kinds["tabular.schema"]["fields"][0]
    assert schema["type"] == "rows" and schema["default"][0]["name"] == "age"
    verifiers = {v["id"]: v for v in client.get(f"{API}/verifiers").json()}
    # A plugin adds its own once another test has started the app, so the built-in ones are a subset.
    assert set(verifiers) >= {"validity", "dedup", "balance", "refusal", "near_dedup", "decontaminate", "fidelity"}
    assert "timeseries" not in verifiers["balance"]["modalities"] and verifiers["refusal"]["modalities"] == ["text"]


def test_create_update_conflict_revisions_and_field_errors(env: Any) -> None:
    client, _ = env
    created = _create(client, "tabular.classification")
    assert created["id"].startswith("dg_") and created["revision"] == 1
    document = created["document"]
    document["settings"]["n_classes"] = 3
    updated = client.put(f"{API}/{created['id']}", json={"name": "churn", "document": document, "base_revision": 1})
    assert updated.status_code == 200 and updated.json()["revision"] == 2
    stale = client.put(f"{API}/{created['id']}", json={"name": "churn", "document": document, "base_revision": 1})
    assert stale.status_code == 409
    document["settings"]["n_classes"] = 1
    bad = client.put(f"{API}/{created['id']}", json={"name": "churn", "document": document, "base_revision": 2})
    assert bad.status_code == 400 and bad.json()["detail"]["field"] == "settings.n_classes"
    assert [r["revision"] for r in client.get(f"{API}/{created['id']}/revisions").json()] == [2, 1]
    listed = client.get(API, params={"modality": "tabular"}).json()
    assert [g["id"] for g in listed] == [created["id"]] and client.get(API, params={"modality": "text"}).json() == []
    assert client.get(f"{API}/{created['id']}", headers={"X-Project-Id": "other"}).status_code == 404


def test_a_preview_of_an_unsaved_document_counts_what_the_verifiers_dropped(env: Any) -> None:
    client, _ = env
    created = _create(client, "text.template", name="intents")
    document = created["document"]
    document["settings"]["templates"] = ["a: same text", "b: other text"]
    document["settings"]["slots"] = []
    response = client.post(f"{API}/{created['id']}/previews", json={"document": document, "rows": 20})
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["funnel"]["generated"] == 20 and preview["funnel"]["kept"] == 2
    assert preview["funnel"]["dropped"] == {"dedup:duplicate": 18}
    assert preview["saved"] is False and {s["fields"]["text"] for s in preview["samples"]} == {
        "same text",
        "other text",
    }


def test_an_image_preview_serves_its_sample_files(env: Any) -> None:
    client, _ = env
    created = _create(client, "image.shapes", name="shapes", image_size=24)
    preview = client.post(f"{API}/{created['id']}/previews", json={"rows": 6}).json()
    sample = preview["samples"][0]
    assert sample["label"] == "synthetic"
    name = sample["after_file"] or sample["before_file"]
    assert (
        name and client.get(f"{API}/{created['id']}/previews/{preview['preview_id']}/files/{name}").status_code == 200
    )


def test_a_speech_generator_previews_clips_and_writes_audio_datasets(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from data_generation.test_speech import fake_model

    from backend.core.engines.data_generation.kinds import speech
    from backend.core.features.data_generators import service as generator_service
    from backend.core.features.data_pipelines import preview_worker

    def in_process(job: Any, hard_limit_seconds: float | None = None) -> dict[str, Any]:
        """The preview child's work in this process, so the fake model below applies (a spawned child would not
        see it)."""
        receiver, sender = multiprocessing.Pipe(duplex=False)
        preview_worker._child(sender, job)
        outcome = receiver.recv()
        assert outcome[0] == "ok", outcome
        result: dict[str, Any] = outcome[1]
        return result

    client, controller = env
    monkeypatch.setattr(speech, "load_speech_model", lambda model, vocoder, voices=None: fake_model())
    monkeypatch.setattr(generator_service, "run_preview", in_process)
    created = _create(client, "audio.speech", name="commands", voices=["slt", "ksp"])
    preview = client.post(f"{API}/{created['id']}/previews", json={"rows": 4}).json()
    sample = preview["samples"][0]
    assert sample["audio_file"] == f"{sample['id']}.wav" and sample["fields"]["transcript"]
    clip = client.get(f"{API}/{created['id']}/previews/{preview['preview_id']}/files/{sample['audio_file']}")
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav" and clip.content[:4] == b"RIFF"

    assert client.post(f"{API}/{created['id']}/runs", json={"rows": 6, "dataset_name": "commands"}).status_code == 202
    folder = Path(controller.run()["output_path"])
    clips = sorted(p.parent.name for p in folder.rglob("*.wav"))  # dedup may drop a repeated clip of the fake model
    assert set(clips) == {"no", "yes"} and 4 <= len(clips) <= 6
    manifest = (folder / "manifest.csv").read_text().splitlines()
    assert manifest[0].startswith("file,") and len(manifest) == len(clips) + 1
    document = client.get(f"{API}/{created['id']}").json()["document"]
    document["output"]["format"] = "audio_text"
    update = {"name": "commands", "document": document, "base_revision": 1}
    assert client.put(f"{API}/{created['id']}", json=update).status_code == 200
    assert client.post(f"{API}/{created['id']}/runs", json={"rows": 4, "dataset_name": "said"}).status_code == 202
    pairs = Path(controller.run()["output_path"])
    rows = [json.loads(line) for line in (pairs / "manifest.jsonl").read_text().splitlines()]
    assert rows and all((pairs / r["audio"]).is_file() and r["audio"].startswith("audio/") for r in rows)
    assert {r["transcript"] for r in rows} <= {"Yes.", "Yes, please.", "No.", "No, thank you."}


def test_a_run_writes_a_dataset_version_and_a_report(env: Any) -> None:
    client, controller = env
    created = _create(client, "tabular.classification", n_classes=3)
    response = client.post(f"{API}/{created['id']}/runs", json={"rows": 300, "dataset_name": "churn-synth"})
    assert response.status_code == 202 and response.json()["execution_id"] == "ex-1"
    assert controller.titles == ["Generate churn"]
    result = controller.run()
    assert result["rows"] == 300 and result["dataset_name"] == "churn-synth"
    manifest = json.loads((Path(result["output_path"]).parent / "dataset.json").read_text())
    assert manifest["produced_by"]["pipeline_id"] == created["id"]
    # The dataset says a generator wrote it and how much of it is synthetic (the explorer's badge and share)
    assert manifest["produced_by"]["kind"] == "data_generator" and manifest["produced_by"]["synthetic_rows"] == 300
    assert not list(Path(result["output_path"]).parents[1].glob(".generated"))
    runs = client.get(f"{API}/{created['id']}/runs").json()
    assert runs[0]["rows_kept"] == 300 and runs[0]["revision"] == 1 and runs[0]["dataset_version"] == "v1"
    report = client.get(f"{API}/{created['id']}/runs/ex-1/report").json()
    assert report["funnel"] == {"generated": 300, "kept": 300, "dropped": {}}
    assert set(report["verifier_metrics"]["balance"]["label_counts"]) == {"0", "1", "2"}
    assert client.get(API).json()[0]["last_run"]["execution_id"] == "ex-1"
    assert client.post(f"{API}/{created['id']}/runs", json={"rows": 10**9}).status_code == 422


def test_a_data_pipeline_uses_a_generator_and_keeps_its_rows_in_train(env: Any, tmp_path: Path) -> None:
    client, controller = env
    generator = _create(client, "tabular.schema", name="people")
    real = tmp_path / "real.csv"
    real.write_text("age,income,plan,churned\n" + "".join(f"{30 + i},{1000 * i},basic,False\n" for i in range(40)))
    document = {
        "nodes": [
            {
                "id": "real",
                "position": {"x": 0, "y": 0},
                "step": "table_file",
                "title": "Real",
                "settings": {"path": str(real)},
            },
            {
                "id": "gen",
                "position": {"x": 0, "y": 0},
                "step": "generator",
                "title": "Gen",
                "settings": {"generator_id": generator["id"], "revision": 1, "rows": 60},
            },
            {"id": "both", "position": {"x": 0, "y": 0}, "step": "combine", "title": "Both", "settings": {}},
            {
                "id": "split",
                "position": {"x": 0, "y": 0},
                "step": "split",
                "title": "Split",
                "settings": {"stratified": False},
            },
            {
                "id": "out",
                "position": {"x": 0, "y": 0},
                "step": "write_dataset",
                "title": "Out",
                "settings": {"dataset": "mixed", "format": "csv"},
            },
        ],
        "edges": [
            {"source": "real", "target": "both"},
            {"source": "gen", "target": "both"},
            {"source": "both", "target": "split"},
            {"source": "split", "target": "out"},
        ],
    }
    pipeline = client.post("/api/v1/data-pipelines", json={"name": "prep", "document": document})
    assert pipeline.status_code == 201, pipeline.text
    pid = pipeline.json()["id"]
    preview = client.post(f"/api/v1/data-pipelines/{pid}/previews", json={"node_id": "gen", "sample_rows": 10})
    assert preview.status_code == 200, preview.text
    assert preview.json()["node_stats"]["gen"]["metrics"]["funnel"]["generated"] == 10
    assert client.post(f"/api/v1/data-pipelines/{pid}/builds").status_code == 202
    result = controller.run()
    assert result["rows"] == 100
    rows = (
        (Path(result["output_path"]) / "data.csv").read_text()
        if Path(result["output_path"]).is_dir()
        else Path(result["output_path"]).read_text()
    )
    assert (
        result["splits"]["train"] >= 60 and result["splits"].get("validation", 0) + result["splits"].get("test", 0) > 0
    )
    assert "split" in rows.splitlines()[0]
    assert client.get(f"{API}/{generator['id']}").json()["used_by"] == [
        {"kind": "data_pipeline", "id": pid, "name": "prep", "revision": 1}
    ]
    refused = client.delete(f"{API}/{generator['id']}")
    assert refused.status_code == 409 and "data pipeline 'prep'" in refused.json()["detail"]
    assert client.delete(f"{API}/{generator['id']}", params={"force": True}).status_code == 204
    gone = client.post(f"/api/v1/data-pipelines/{pid}/previews", json={"node_id": "gen", "sample_rows": 5}).json()
    assert any("No revision 1 of generator" in d["message"] for d in gone["diagnostics"])


class ChatServer:
    """A local server speaking the OpenAI chat API: answers each request with the rows it asks for."""

    def __init__(self) -> None:
        import re
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        requests: list[dict[str, Any]] = []
        self.requests = requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append({"path": self.path, **body})
                user = body["messages"][1]["content"]
                count = int(re.search(r"Write (\d+) different", user).group(1))  # type: ignore[union-attr]
                label = re.search(r"whose label is '([\w-]+)'", user).group(1)  # type: ignore[union-attr]
                topic = user.split("Topic: ", 1)[1].split(".", 1)[0]
                rows = [
                    {"text": f"{label} {topic} case {len(requests)} variant {chr(97 + i) * (i + 1)}"}
                    for i in range(count)
                ]
                answer = {
                    "choices": [{"message": {"content": json.dumps({"rows": rows})}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 300},
                }
                data = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def chat_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[ChatServer]:
    server = ChatServer()
    monkeypatch.setattr(settings, "DATA_GENERATION_LLM_URLS", [server.url])
    yield server
    server.close()


def test_an_llm_generator_previews_estimates_and_runs_with_a_cost_cap(env: Any, chat_server: ChatServer) -> None:
    client, controller = env
    created = _create(
        client,
        "text.llm",
        name="support",
        backend="openai_compatible",
        base_url=chat_server.url,
        model="local-model",
        api_key="",
        price_input=1.0,
        price_output=2.0,
        rows_per_request=5,
    )
    gid = created["id"]
    preview = client.post(f"{API}/{gid}/previews", json={"rows": 10})
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["funnel"]["generated"] == 10 and body["generation"]["requests"] == 2
    assert body["generation"]["cost"] == pytest.approx(2 * (200 * 1.0 + 300 * 2.0) / 1e6)
    assert (
        chat_server.requests[0]["path"] == "/v1/chat/completions" and chat_server.requests[0]["model"] == "local-model"
    )
    again = client.post(f"{API}/{gid}/previews", json={"rows": 10}).json()  # the same prompts: answered from the cache
    assert again["generation"]["cached"] == 2 and again["generation"]["cost"] == 0 and len(chat_server.requests) == 2

    estimate = client.get(f"{API}/{gid}/estimate", params={"rows": 100}).json()
    assert estimate["requests"] == 20 and estimate["cost_cap"] == 5.0 and estimate["max_cost"] > 0
    tabular = _create(client, "tabular.classification", name="plain")
    assert client.get(f"{API}/{tabular['id']}/estimate").status_code == 400

    response = client.post(f"{API}/{gid}/runs", json={"rows": 15, "dataset_name": "support-synth", "cost_cap": 2.5})
    assert response.status_code == 202, response.text
    node = controller.started[-1].document["nodes"][0]
    assert node["settings"]["max_cost"] == 2.5
    result = controller.run()
    assert result["rows"] > 0
    run = client.get(f"{API}/{gid}/runs").json()[0]
    assert run["cost"] is not None and run["cost"] > 0
    report = client.get(f"{API}/{gid}/runs/{run['execution_id']}/report").json()
    assert report["generation"]["cost_cap"] == 2.5 and report["generation"]["model"] == "local-model"


def test_an_llm_generator_refuses_a_private_server_nobody_listed(env: Any) -> None:
    client, _ = env
    created = _create(
        client, "text.llm", name="local", backend="openai_compatible", base_url="http://127.0.0.1:9/v1", api_key=""
    )
    preview = client.post(f"{API}/{created['id']}/previews", json={"rows": 5}).json()
    assert preview["funnel"] is None
    assert any("must use https" in d["message"] or "private network" in d["message"] for d in preview["diagnostics"])


def test_fidelity_utility_spot_checks_and_exclusions_of_a_run(env: Any) -> None:
    """D25 phase 3: a run compared with a real dataset, its utility evaluated, rows marked bad in a spot check and
    left out of the next run."""
    client, controller = env
    source = _kind(client, "tabular.classification")["default_document"]
    real_gen = client.post(API, json={"name": "real-source", "document": {**source, "seed": 7}}).json()
    client.post(f"{API}/{real_gen['id']}/runs", json={"rows": 400, "dataset_name": "churn-real"})
    real_id = controller.run()["dataset_id"]

    document = {**source, "verifiers": [*source["verifiers"], {"id": "fidelity", "settings": {"dataset_id": real_id}}]}
    created = client.post(API, json={"name": "churn", "document": document}).json()
    gid = created["id"]
    client.post(f"{API}/{gid}/runs", json={"rows": 300, "dataset_name": "churn-synth"})
    controller.run()
    report = client.get(f"{API}/{gid}/runs/ex-2/report").json()
    fidelity = report["verifier_metrics"]["fidelity"]
    assert fidelity["dataset_id"] == real_id and 0 < fidelity["score"] <= 1 and fidelity["columns"]
    assert report["utility"] is None and report["exclusions"] == 0

    response = client.post(f"{API}/{gid}/runs/ex-2/utility", json={"dataset_id": real_id, "target": "label"})
    assert response.status_code == 200, response.text
    utility = response.json()
    assert set(utility["models"]) == {"synthetic", "real", "real_plus_synthetic"} and utility["test_rows"] == 120
    assert client.get(f"{API}/{gid}/runs/ex-2/report").json()["utility"]["models"] == utility["models"]
    own = client.get(f"{API}/{gid}/runs").json()[0]["dataset_id"]
    refused = client.post(f"{API}/{gid}/runs/ex-2/utility", json={"dataset_id": own, "target": "label"})
    assert refused.status_code == 400 and refused.json()["detail"]["field"] == "dataset_id"
    no_target = client.post(f"{API}/{gid}/runs/ex-2/utility", json={"dataset_id": real_id, "target": "nope"})
    assert no_target.status_code == 400 and no_target.json()["detail"]["field"] == "target"

    sample = client.get(f"{API}/{gid}/runs/ex-2/sample", params={"rows": 5, "seed": 3}).json()
    assert len(sample["rows"]) == 5 and sample["total"] == 300 and not any(r["excluded"] for r in sample["rows"])
    marked = [r["key"] for r in sample["rows"][:2]]
    updated = client.post(f"{API}/{gid}/exclusions", json={"keys": marked, "base_revision": 1})
    assert updated.status_code == 200 and updated.json()["document"]["exclusions"] == marked
    stale = client.post(f"{API}/{gid}/exclusions", json={"keys": marked, "base_revision": 1})
    assert stale.status_code == 409
    again = client.get(f"{API}/{gid}/runs/ex-2/sample", params={"rows": 5, "seed": 3}).json()
    assert [r["excluded"] for r in again["rows"]] == [True, True, False, False, False]

    client.post(f"{API}/{gid}/runs", json={"rows": 300, "dataset_name": "churn-synth"})
    controller.run()
    rerun = client.get(f"{API}/{gid}/runs/ex-3/report").json()
    assert rerun["funnel"]["dropped"].get("excluded:marked_bad") == 2 and rerun["exclusions"] == 2
    cleared = client.post(f"{API}/{gid}/exclusions", json={"keys": [], "remove": True, "base_revision": 2}).json()
    assert cleared["document"]["exclusions"] == [] and cleared["revision"] == 3
    assert client.post(f"{API}/{gid}/exclusions", json={"keys": ["not-a-key"], "base_revision": 3}).status_code == 422


def test_a_fitted_generator_learns_from_a_dataset_and_its_run_reports_the_fit(env: Any) -> None:
    """D25 phase 4a: rows drawn from a model fitted to a project table, compared with it by the fidelity verifier."""
    client, controller = env
    source = _kind(client, "tabular.classification")["default_document"]
    real = client.post(API, json={"name": "real-source", "document": {**source, "seed": 11}}).json()
    client.post(f"{API}/{real['id']}/runs", json={"rows": 500, "dataset_name": "churn-real"})
    real_id = controller.run()["dataset_id"]

    kind = _kind(client, "tabular.fitted")
    field = next(f for f in kind["fields"] if f["key"] == "dataset_id")
    assert field["optionsFrom"] == "datasets"
    document = kind["default_document"]
    document["settings"].update({"dataset_id": real_id, "method": "gaussian_copula"})
    document["verifiers"].append({"id": "fidelity", "settings": {"dataset_id": real_id}})
    created = client.post(API, json={"name": "like-churn", "document": document})
    assert created.status_code == 201, created.text
    gid = created.json()["id"]
    assert client.get(f"{API}/{gid}/estimate").status_code == 400  # a fit costs no money: there is no estimate
    client.post(f"{API}/{gid}/runs", json={"rows": 300, "dataset_name": "like-churn"})
    result = controller.run()
    assert result["rows"] > 200
    report = client.get(f"{API}/{gid}/runs/ex-2/report").json()
    fitted = report["generation"]["fitted"]
    assert fitted["method"] == "gaussian_copula" and fitted["train_rows"] == 500 and "label" in fitted["columns"]
    assert report["verifier_metrics"]["fidelity"]["score"] > 0.8
    bad = client.post(API, json={"name": "x", "document": {**document, "settings": {**document["settings"], "method": "nope"}}})
    assert bad.status_code == 400 and bad.json()["detail"]["field"].startswith("settings")
