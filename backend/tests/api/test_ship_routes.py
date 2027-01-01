"""The evaluate-and-ship screens' routes (d21): models registry, evaluation reports, deployments, batch jobs, artifacts.

A tiny image classifier is trained and evaluated for real; runs are stored in a temporary run store, and every route
is checked to answer only for the request's project.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from first_party_plugins import registered, without_plugin_entries
from PIL import Image

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
from backend.core.engines.ml.inference.batch import run_batch_inference
from backend.core.engines.ml.inference.config import BatchInferenceConfig
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph
from backend.core.features.evaluation.reports import write_mistakes
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.run_store import RunStore

VISION, OTHER = "vision", "other"
EVAL_ID = "11111111-1111-4111-8111-111111111111"
BATCH_ID = "22222222-2222-4222-8222-222222222222"
DEPLOY_ID = "33333333-3333-4333-8333-333333333333"


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """An image classifier on 8 images, its evaluation report with mistakes, and its batch predictions."""
    root = tmp_path_factory.mktemp("ship")
    rng = np.random.default_rng(1)
    for name, channel in (("red", 0), ("blue", 2)):
        (root / "var" / "imgs" / name).mkdir(parents=True)
        for i in range(4):
            arr = rng.integers(0, 60, size=(16, 16, 3), dtype=np.uint8)
            arr[..., channel] = 220
            Image.fromarray(arr).save(root / "var" / "imgs" / name / f"{i}.png")
    found = get_template("small_resnet_cnn")
    assert found is not None
    package = copy.deepcopy(found["package"])
    head = next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")
    head["params"]["out_features"] = 2
    model = root / "var" / "models" / "training" / "1"
    train_graph(
        GraphTrainingParams(
            package=package, dataset_path=str(root / "var" / "imgs"), output_dir=str(model), batch_size=4, num_epochs=1
        )
    )
    # Evaluate on a copy of the folder so every image is scored (not only the held-out ones).
    other = root / "var" / "imgs-eval"
    other.mkdir()
    for f in (root / "var" / "imgs").rglob("*.png"):
        (other / f.parent.name).mkdir(exist_ok=True)
        (other / f.parent.name / f.name).write_bytes(f.read_bytes())
    result = evaluate_graph_model(str(model), str(other))
    report = root / "var" / "data" / "evaluations" / f"{EVAL_ID}.json"
    report.parent.mkdir(parents=True)
    mistakes = result.pop("mistakes")
    result["mistakes_total"] = len(mistakes)
    write_mistakes(report, mistakes)
    report.write_text(json.dumps(result))
    options = BatchInferenceConfig().model_dump(
        include={"max_rows", "batch_size", "top_k", "prompt_words", "max_new_tokens", "temperature", "text_field"}
    )
    batch = run_batch_inference(str(model), str(other), root / "var" / "data" / "predictions" / BATCH_ID, options)
    return {
        "root": root,
        "model": model,
        "data": other,
        "report": report,
        "predictions": Path(batch["output_path"]),
    }


def _runs(paths: dict[str, Path]) -> list[dict[str, Any]]:
    model, data = str(paths["model"]), str(paths["data"])
    vision = {
        "execution_id": "run-a",
        "pipeline_name": "retina",
        "status": "completed",
        "started_at": "2026-12-18T10:00:00+00:00",
        "project_id": VISION,
        "run_number": 3,
        "environment": {
            "code_version": "fedcba9876543210",
            "code_version_source": "build",
            "python": "3.12.7",
            "packages": {"torch": "2.6.0", "transformers": None, "peft": None, "numpy": "2.2.0"},
            "device": "cpu",
            "captured_at": "2026-12-18T10:00:00+00:00",
        },
        "steps": [
            {
                "node_id": "train",
                "name": "Train",
                "type": "model_training",
                "status": "completed",
                "job_id": "44444444-4444-4444-8444-444444444444",
                "outputs": {"model_path": model},
                "resolved_inputs": {"config.dataset_path": data},
                "input_hashes": {"dataset_config.dataset_path": {"kind": "data", "path": data, "sha256": "cd" * 32}},
            },
            {
                "node_id": "eval",
                "name": "Evaluate",
                "type": "model_evaluation",
                "status": "completed",
                "job_id": EVAL_ID,
                "ended_at": "2026-12-18T10:05:00+00:00",
                "settings": {"model_path": model, "dataset_path": data},
                "outputs": {"report_path": str(paths["report"])},
                "resolved_inputs": {"config.model_path": model, "config.dataset_path": data},
            },
            {
                "node_id": "batch",
                "name": "Batch",
                "type": "batch_inference",
                "status": "completed",
                "job_id": BATCH_ID,
                "started_at": "2026-12-18T10:06:00+00:00",
                "settings": {"model_path": model, "dataset_path": data, "batch_size": 32},
                "outputs": {"output_path": str(paths["predictions"])},
                "resolved_inputs": {"config.model_path": model, "config.dataset_path": data},
            },
            {
                "node_id": "deploy",
                "name": "Deploy",
                "type": "model_deployment",
                "status": "completed",
                "job_id": DEPLOY_ID,
                "settings": {"model_path": model, "replicas": 2, "require_api_key": False},
                "outputs": {"endpoint": "http://localhost:49213", "routes": "POST /predict"},
                "resolved_inputs": {"config.model_path": model},
            },
        ],
    }
    other = {
        "execution_id": "run-b",
        "pipeline_name": "elsewhere",
        "status": "completed",
        "started_at": "2026-12-18T09:00:00+00:00",
        "project_id": OTHER,
        "steps": [
            {
                "node_id": "train",
                "name": "Train",
                "type": "model_training",
                "status": "completed",
                "job_id": "55555555-5555-4555-8555-555555555555",
                "outputs": {"model_path": str(paths["root"] / "var" / "models" / "training" / "9")},
            }
        ],
    }
    return [vision, other]


class _FakeDeployer:
    def __init__(self) -> None:
        self.restarted: list[str] = []
        self.upgraded: list[dict[str, Any]] = []
        self.calls: list[tuple[str, str, str]] = []

    def list_deployments(self) -> list[dict[str, Any]]:
        return [
            {"deployment_id": DEPLOY_ID, "container": "c0", "status": "running", "started_at": "2026-12-18T10:10:00Z"},
            {"deployment_id": DEPLOY_ID, "container": "c1", "status": "exited", "started_at": None},
        ]

    def restart(self, deployment_id: str) -> dict[str, Any]:
        self.restarted.append(deployment_id)
        return {"deployment_id": deployment_id, "restarted_containers": ["c0", "c1"]}

    def call_model(
        self,
        container: dict[str, Any],
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> Any:
        """Every call answers ok; the calls are recorded (the replica called, method, path)."""
        from backend.core.features.deployment.model_http import ModelAnswer

        self.calls.append((str(container.get("container")), method, path))
        return ModelAnswer(200, b'{"status": "ok"}', "application/json", 1.0)

    def upgrade(
        self, model_path: str, deployment_id: str, context_root: Path, report: Any, should_stop: Any, **options: Any
    ) -> dict[str, Any]:
        self.upgraded.append({"model_path": model_path, "deployment_id": deployment_id, **options})
        return {"deployment_id": deployment_id, "upgraded_containers": ["c0"]}


FAKE_DEPLOYER = _FakeDeployer()


@pytest.fixture
def client(trained: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from backend.api.routes import batch_inference, deployment, evaluation, models, pipeline
    from backend.core.features.deployment import deployments
    from backend.core.platform.config import settings
    from backend.dependencies import ship

    root = trained["root"]
    monkeypatch.setattr(settings, "RUNTIME_PATH", root / "var")
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [])
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", root / "var" / "data")
    fake = FAKE_DEPLOYER
    fake.restarted.clear()
    fake.upgraded.clear()
    fake.calls.clear()
    monkeypatch.setattr(deployments, "get_deployer", lambda: fake)
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    stores: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        stores["runs"] = RunStore(url)
        await stores["runs"].start()
        for run in _runs(trained):
            await stores["runs"].save(run)
        stores["registry"] = RegistryStore(url)
        yield
        await stores["runs"].close()
        await stores["registry"].close()

    app = FastAPI(lifespan=lifespan)

    @app.middleware("http")
    async def project(request: Request, call_next: Any) -> Any:
        request.state.project_id = request.headers.get("X-Project-Id") or VISION
        return await call_next(request)

    for module in (models, evaluation, deployment, batch_inference, pipeline):
        app.include_router(module.router, prefix="/api/v1")
    app.dependency_overrides[ship.get_run_store] = lambda: stores["runs"]
    app.dependency_overrides[ship.get_registry] = lambda: stores["registry"]
    with TestClient(app) as test_client:
        yield test_client


OTHER_HEADERS = {"X-Project-Id": OTHER}


def _register(client: TestClient, model: Path) -> None:
    made = client.post(
        "/api/v1/models", json={"name": "colours", "task": "image_classification", "model_uri": str(model)}
    )
    assert made.status_code == 201, made.text


def test_models_register_list_promote_and_stay_in_their_project(client: TestClient, trained: dict[str, Path]) -> None:
    assert client.get("/api/v1/models").json() == []
    bad = client.post("/api/v1/models", json={"name": "Bad Name", "task": "image_classification"})
    assert bad.status_code == 400
    elsewhere = client.post(
        "/api/v1/models",
        json={"name": "x", "task": "other", "model_uri": str(trained["root"] / "var" / "models" / "training" / "9")},
    )
    assert elsewhere.status_code == 400 and "not a model written" in elsewhere.text
    _register(client, trained["model"])
    assert client.post("/api/v1/models", json={"name": "colours", "task": "other"}).status_code == 409

    model = client.get("/api/v1/models/colours").json()
    assert model["classes"] == ["blue", "red"]
    v1 = model["versions"][0]
    assert v1["version"] == 1 and v1["source"]["run_number"] == 3 and v1["source"]["step_name"] == "Train"
    assert set(v1["metrics"]) == {"accuracy", "macro_f1"} and v1["metrics_provisional"] is False
    assert model["metric_labels"]["macro_f1"] == "Macro F1"

    again = client.post(
        "/api/v1/models/colours/versions", json={"model_uri": str(trained["model"]), "stage": "production"}
    )
    assert again.status_code == 201 and again.json()["version"] == 2
    promoted = client.patch("/api/v1/models/colours/versions/1", json={"stage": "production"})
    assert promoted.json()["stage"] == "production"
    listed = client.get("/api/v1/models").json()
    assert listed[0]["production_version"] == 1 and listed[0]["version_count"] == 2  # v2 was archived
    # The list can be read a page at a time; without limit it is every model.
    assert client.get("/api/v1/models", params={"limit": 1}).json() == listed[:1]
    assert client.get("/api/v1/models", params={"limit": 1, "offset": 1}).json() == []
    assert client.get("/api/v1/models", params={"limit": 0}).status_code == 422

    detail = client.get("/api/v1/models/colours/versions/1").json()
    assert detail["evaluation_report_id"] == EVAL_ID and detail["confusion_matrix"]["labels"] == ["blue", "red"]
    assert detail["deployments"] == [DEPLOY_ID] and detail["reproducibility"]["seed"] == 42
    assert detail["reproducibility"] == {  # from the producing run (ISS-0111)
        "code_version": "fedcba9",
        "environment": "Python 3.12.7 · torch 2.6.0 · CPU",
        "data_hash": "sha256:" + "cd" * 32,
        "seed": 42,
    }
    assert [c["kind"] for c in detail["lineage"]][-2:] == ["model", "deployment"]

    assert client.get("/api/v1/models", headers=OTHER_HEADERS).json() == []
    assert client.get("/api/v1/models/colours", headers=OTHER_HEADERS).status_code == 404
    assert client.get("/api/v1/models/colours/versions/9").status_code == 404


def test_model_card_saves_sections_and_reads_facts(client: TestClient, trained: dict[str, Path]) -> None:
    _register(client, trained["model"])
    card = client.get("/api/v1/models/colours/versions/1/card").json()
    assert card["sections"]["summary"] == "" and card["training_data"]["samples"] == 8
    assert {f["key"] for f in card["facts"]} >= {"version", "size", "input", "output", "serving"}
    assert card["slices"][0]["samples"] == 8
    sections = {**card["sections"], "summary": "Tells red from blue", "licence": "Internal"}
    saved = client.put(
        "/api/v1/models/colours/versions/1/card", json={"sections": sections, "training_data_notes": "n"}
    )
    assert saved.status_code == 200
    assert saved.json()["sections"]["summary"] == "Tells red from blue" and saved.json()["updated_by"]
    assert saved.json()["training_data"]["notes"] == "n"
    assert client.get("/api/v1/models/colours/versions/1/card", headers=OTHER_HEADERS).status_code == 404


def test_export_formats_list_implemented_exporters_and_refuse_others(
    client: TestClient, trained: dict[str, Path]
) -> None:
    _register(client, trained["model"])
    with without_plugin_entries("optimization"):
        missing = client.get("/api/v1/models/colours/versions/1/export-formats").json()["formats"][0]
        assert missing["id"] == "onnx" and missing["status"] == "unsupported" and missing["plugin"] == "onnx"
        assert "install or enable the ONNX plugin" in missing["reason"]
        no_plugin = client.post("/api/v1/models/colours/versions/1/exports", json={"format": "onnx", "options": {}})
        assert no_plugin.status_code == 400 and "ONNX plugin" in no_plugin.json()["detail"]
    with registered("modelwright-onnx"):
        catalog = client.get("/api/v1/models/colours/versions/1/export-formats").json()
    status = {f["id"]: f["status"] for f in catalog["formats"]}
    assert status["onnx"] == "supported" and status["tensorrt"] == "coming_soon"
    assert status["huggingface"] == "not_applicable" and catalog["model_kind"] == "graph"
    assert catalog["input_spec"].startswith("image float32")
    refused = client.post("/api/v1/models/colours/versions/1/exports", json={"format": "coreml", "options": {}})
    assert refused.status_code == 400
    options = client.post(
        "/api/v1/models/colours/versions/1/exports", json={"format": "onnx", "options": {"opset": 17}}
    )
    assert options.status_code == 400


def test_evaluation_reports_list_detail_mistakes_and_thumbnail(client: TestClient, trained: dict[str, Path]) -> None:
    page = client.get("/api/v1/evaluation/reports").json()
    assert [r["report_id"] for r in page["items"]] == [EVAL_ID] and page["items"][0]["samples"] == 8
    assert page["items"][0]["headline_labels"]["macro_f1"] == "Macro F1"  # the backend names the metrics (ISS-0671)
    assert client.get("/api/v1/evaluation/reports", headers=OTHER_HEADERS).json()["items"] == []
    report = client.get(f"/api/v1/evaluation/reports/{EVAL_ID}").json()
    assert [t["key"] for t in report["tiles"]] == ["accuracy", "macro_f1", "average_precision", "loss"]
    # The evaluation now runs the leakage check and slices (ISS-0112); the tiny solid-colour images are all twins.
    assert report["leakage_check"]["status"] in ("failed", "passed", "not_run")
    assert all(s["name"].startswith(("Class: ", "split: ")) for s in report["slices"])
    total = report["mistakes_total"]
    mistakes = client.get(f"/api/v1/evaluation/reports/{EVAL_ID}/mistakes", params={"limit": 50}).json()
    assert len(mistakes["items"]) == total
    confidences = [m["confidence"] for m in mistakes["items"]]
    assert confidences == sorted(confidences, reverse=True)
    if total:
        first = mistakes["items"][0]
        image = client.get(first["image_url"])
        assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    missing = client.get(f"/api/v1/evaluation/reports/{EVAL_ID}/samples/999/image")
    assert missing.status_code == 404
    assert client.get(f"/api/v1/evaluation/reports/{EVAL_ID}", headers=OTHER_HEADERS).status_code == 404
    compared = client.get(f"/api/v1/evaluation/reports/{EVAL_ID}", params={"compare_to": EVAL_ID}).json()
    assert compared["tiles"][0]["delta"] == 0


def test_deployments_join_steps_with_containers(client: TestClient, trained: dict[str, Path]) -> None:
    listed = client.get("/api/v1/deployment/deployments").json()
    assert len(listed) == 1
    dep = listed[0]
    assert (dep["deployment_id"], dep["status"], dep["replicas_ready"], dep["replicas_desired"]) == (
        DEPLOY_ID,
        "degraded",
        1,
        2,
    )
    paged = client.get("/api/v1/deployment/deployments", params={"limit": 1}).json()
    listed[0].pop("uptime_seconds")  # the clock may tick between the two calls
    paged[0].pop("uptime_seconds")
    assert paged == listed
    assert client.get("/api/v1/deployment/deployments", params={"limit": 1, "offset": 1}).json() == []
    detail = client.get("/api/v1/deployment/deployments/latest").json()
    assert detail["health"]["status"] == "ok" and detail["routes"] == ["POST /predict"]
    assert detail["traffic_24h"] is None and detail["input_kind"] == "image_folder" and "predict" in detail["usage"]
    restarted = client.post(f"/api/v1/deployment/deployments/{DEPLOY_ID}/restart")
    assert restarted.status_code == 202 and FAKE_DEPLOYER.restarted == [DEPLOY_ID]
    bad_route = client.post(f"/api/v1/deployment/deployments/{DEPLOY_ID}/predict", json={"route": "/admin", "body": {}})
    assert bad_route.status_code == 400
    # 'Try it' and the health probe go to the running replica through the deployer (the runner in Compose: ISS-0165).
    tried = client.post(f"/api/v1/deployment/deployments/{DEPLOY_ID}/predict", json={"route": "/info", "body": {}})
    assert tried.status_code == 200 and tried.json()["body"] == {"status": "ok"}
    assert ("c0", "GET", "/health") in FAKE_DEPLOYER.calls and ("c0", "GET", "/info") in FAKE_DEPLOYER.calls


def test_an_older_deployment_is_upgraded_in_place_with_a_new_routing_token(client: TestClient) -> None:
    from backend.core.features.deployment.deployer import deployment_root
    from backend.core.features.deployment.deployments import ROUTING_TOKEN_SUFFIX, secret_file

    step = {"job_id": DEPLOY_ID, "project_id": VISION}
    assert secret_file(step, ROUTING_TOKEN_SUFFIX) is None  # deployed before rollouts existed
    upgraded = client.post(f"/api/v1/deployment/deployments/{DEPLOY_ID}/routing-token")
    assert upgraded.status_code == 200 and upgraded.json()["deployment_id"] == DEPLOY_ID
    token = secret_file(step, ROUTING_TOKEN_SUFFIX)
    (sent,) = FAKE_DEPLOYER.upgraded
    assert token and sent["routing_token"] == token and sent["api_key"] == "" and sent["deployment_id"] == DEPLOY_ID
    again = client.post(f"/api/v1/deployment/deployments/{DEPLOY_ID}/routing-token")
    assert again.status_code == 200 and secret_file(step, ROUTING_TOKEN_SUFFIX) != token  # rotated
    other = client.post(f"/api/v1/deployment/deployments/{DEPLOY_ID}/routing-token", headers=OTHER_HEADERS)
    assert other.status_code == 404
    (deployment_root(VISION) / f"{DEPLOY_ID}.{ROUTING_TOKEN_SUFFIX}").unlink()
    assert client.get("/api/v1/deployment/deployments", headers=OTHER_HEADERS).json() == []
    assert client.get(f"/api/v1/deployment/deployments/{DEPLOY_ID}", headers=OTHER_HEADERS).status_code == 404


def test_batch_jobs_summary_and_predictions_pages(client: TestClient, trained: dict[str, Path]) -> None:
    jobs = client.get("/api/v1/batch-inference/jobs").json()
    assert [j["job_id"] for j in jobs["items"]] == [BATCH_ID] and jobs["items"][0]["rows_written"] == 8
    summary = client.get(f"/api/v1/batch-inference/jobs/{BATCH_ID}/summary").json()
    assert summary["processed"] == 8 and summary["total"] == 8 and summary["unit"] == "images"
    assert sum(c["count"] for c in summary["class_counts"]) == 8
    first = client.get(f"/api/v1/batch-inference/jobs/{BATCH_ID}/predictions", params={"limit": 5}).json()
    assert len(first["items"]) == 5 and first["next_cursor"] == "5"
    rest = client.get(
        f"/api/v1/batch-inference/jobs/{BATCH_ID}/predictions", params={"limit": 5, "cursor": first["next_cursor"]}
    ).json()
    assert len(rest["items"]) == 3 and rest["next_cursor"] is None
    assert client.get(f"/api/v1/batch-inference/jobs/{BATCH_ID}/summary", headers=OTHER_HEADERS).status_code == 404


def test_artifacts_summary_entries_overview_and_preview(
    client: TestClient, trained: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.tenancy.identity import store as identity

    class _Identity:
        async def project(self, project_id: str) -> dict[str, Any]:
            return {"name": "Vision experiments"}

    monkeypatch.setattr(identity, "get_identity_store", lambda: _Identity())
    summary = client.get("/api/v1/pipelines/artifacts/summary").json()
    counts = {c["category"]: c["count"] for c in summary["categories"]}
    assert counts["model"] == 1 and counts["report"] == 1 and counts["predictions"] == 1 and counts["endpoint"] == 1
    assert summary["project_name"] == "Vision experiments"
    models = client.get("/api/v1/pipelines/artifacts/entries", params={"category": "model"}).json()
    assert models[0]["name"] == "training/1" and models[0]["status"] == "succeeded" and models[0]["run_number"] == 3
    model_uri = str(trained["model"])
    overview = client.get("/api/v1/pipelines/artifacts/overview", params={"uri": model_uri}).json()
    assert overview["step_label"] == "Train" and "spec.json" in {f["name"] for f in overview["files"]}
    assert any(label.startswith("Evaluate") for label in overview["used_by"])
    preview = client.get("/api/v1/pipelines/artifacts/preview", params={"uri": model_uri, "file": "spec.json"}).json()
    assert preview["format"] == "json" and '"kind"' in preview["content"]
    outside = client.get("/api/v1/pipelines/artifacts/preview", params={"uri": model_uri, "file": "../../../x"})
    assert outside.status_code == 404
    assert (
        client.get("/api/v1/pipelines/artifacts/overview", params={"uri": model_uri}, headers=OTHER_HEADERS).status_code
        == 404
    )


def test_evaluation_lists_wrong_predictions_most_confident_first() -> None:
    import torch

    from backend.core.engines.ml.tasks.metrics import mistakes as _mistakes

    logits = torch.tensor([[2.0, 0.0], [0.0, 3.0], [0.0, 1.0], [1.0, 0.0]])
    truth = torch.tensor([1, 0, 0, 0])  # rows 0-2 are wrong, row 3 is right
    found = _mistakes(logits, truth, ["a", "b"], [10, 11, 12, 13], ["x/0.png", "x/1.png", "x/2.png", "x/3.png"])
    assert [m["sample_id"] for m in found] == ["11", "10", "12"]
    assert found[0] == {
        "sample_id": "11",
        "file": "x/1.png",
        "true_class": "a",
        "predicted_class": "b",
        "confidence": pytest.approx(0.9526, abs=1e-4),
    }


def test_registry_deletes_versions_and_models_but_not_deployed_ones(
    client: TestClient, trained: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.features.registry.service import ModelRegistry

    _register(client, trained["model"])
    client.post("/api/v1/models/colours/versions", json={"model_uri": str(trained["model"])})
    refused = client.delete("/api/v1/models/colours/versions/1")
    assert refused.status_code == 409 and "remove its deployment" in refused.json()["detail"]
    assert client.delete("/api/v1/models/colours").status_code == 409

    async def not_deployed(self: ModelRegistry, project_id: str, model_uri: str) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(ModelRegistry, "_deployments", not_deployed)
    assert client.delete("/api/v1/models/colours/versions/1", headers=OTHER_HEADERS).status_code == 404
    assert client.delete("/api/v1/models/colours/versions/1").status_code == 204
    assert [v["version"] for v in client.get("/api/v1/models/colours").json()["versions"]] == [2]
    assert client.delete("/api/v1/models/colours/versions/1").status_code == 404
    assert client.delete("/api/v1/models/colours", headers=OTHER_HEADERS).status_code == 404
    assert client.delete("/api/v1/models/colours").status_code == 204
    assert client.get("/api/v1/models").json() == []
    assert trained["model"].exists()  # the files stay with the run


def test_the_lineage_strip_names_the_objects_connected_to_each_page(
    client: TestClient, trained: dict[str, Path]
) -> None:
    def strip(status: int = 200, headers: dict[str, str] | None = None, **params: str) -> dict[str, Any]:
        found = client.get("/api/v1/pipelines/lineage/strip", params=params, headers=headers)
        assert found.status_code == status, found.text
        return {s["kind"]: s for s in found.json()["stages"]} if status == 200 else {}

    model, data = str(trained["model"]), str(trained["data"])
    unnamed = strip(uri=model)["model"]["items"][0]
    assert unnamed["id"] is None and unnamed["label"] == "From run #3" and unnamed["current"] is True
    _register(client, trained["model"])

    of_model = strip(uri=model)
    assert list(of_model) == ["data", "run", "model", "deployment"]
    assert of_model["model"]["items"][0] | {"uri": ""} == {
        "label": "colours v1", "detail": None, "id": "colours", "version": 1, "uri": "", "current": True,
    }
    assert of_model["data"]["items"][0]["label"] == "imgs-eval" and of_model["data"]["items"][0]["id"] is None
    assert [r["label"] for r in of_model["run"]["items"]] == ["Run #3"] and of_model["run"]["items"][0]["id"] == "run-a"
    assert of_model["deployment"]["items"][0]["id"] == DEPLOY_ID

    # The same objects from the other pages, each marking its own.
    pages = {"data": {"uri": data}, "run": {"execution_id": "run-a"}, "deployment": {"deployment_id": DEPLOY_ID}}
    for kind, params in pages.items():
        found = strip(**params)
        assert list(found) == ["data", "run", "model", "deployment"], kind
        assert [k for k, s in found.items() if any(i["current"] for i in s["items"])] == [kind]
        assert [i["label"] for i in found["model"]["items"]] == ["colours v1"]

    assert strip(uri=model, headers=OTHER_HEADERS) == {}
    strip(404, OTHER_HEADERS, execution_id="run-a")
    strip(404, OTHER_HEADERS, deployment_id=DEPLOY_ID)
    strip(422)
    strip(422, uri=model, execution_id="run-a")
