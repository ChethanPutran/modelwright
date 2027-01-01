"""Monitoring, alerts, rollouts and PDF exports (d21 Monitoring, Rollout; D22 §3.4).

The model containers are faked: a fake deployer lists them and a fake ``fetch`` answers their ``/metrics``, so the real
collector, store, drift, alert evaluator, rollout engine and controller run without Docker. The traffic split is a fake
``TrafficControl`` that records what it was told.
"""

from __future__ import annotations

import copy
import shutil
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.core.features.deployment.deployments import Deployments
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.monitoring import MetricsCollector, MonitoringStore
from backend.core.features.registry.store import RegistryStore
from backend.core.features.rollouts import RolloutController, RolloutEngine, RolloutStore
from backend.core.features.rollouts.controller import START_GRACE
from backend.core.pipeline.engine.run_store import RunStore

from .test_ship_routes import DEPLOY_ID, EVAL_ID, OTHER, VISION, _runs, trained

__all__ = ["trained"]  # the module-scoped fixture, shared with test_ship_routes

OTHER_HEADERS = {"X-Project-Id": OTHER}
DEPLOYMENTS = "/api/v1/deployment/deployments"
CANDIDATE_JOB = "66666666-6666-4666-8666-666666666666"


class FakeDeployer:
    """Two replicas and, while a rollout runs, a candidate container."""

    def __init__(self) -> None:
        self.candidate: int | None = None
        self.restarts = 0

    def list_deployments(self) -> list[dict[str, Any]]:
        out = [
            {
                "deployment_id": DEPLOY_ID,
                "container": f"r{i}",
                "role": "replica",
                "model_version": None,
                "restart_count": self.restarts if i == 0 else 0,
                "status": "running",
                "endpoint": f"http://localhost:4900{i}",
                "started_at": "2026-12-18T10:10:00Z",
            }
            for i in range(2)
        ]
        if self.candidate is not None:
            out.append(
                {
                    "deployment_id": DEPLOY_ID,
                    "container": "cand",
                    "role": "candidate",
                    "model_version": self.candidate,
                    "restart_count": 0,
                    "status": "running",
                    "endpoint": "http://localhost:49009",
                    "started_at": None,
                }
            )
        return out


class FakeTraffic:
    """Records the split instead of calling the replicas."""

    def __init__(self, deployer: FakeDeployer) -> None:
        self.deployer = deployer
        self.splits: list[int] = []
        self.stopped: list[int] = []

    def check(self, step: dict[str, Any]) -> None:
        return None

    async def start_candidate(self, step: dict[str, Any], version: int, model_uri: str, cancelled: Any) -> str:
        self.deployer.candidate = version
        return "http://cand:8000"

    async def set_split(self, step: dict[str, Any], version: int, percent: int) -> None:
        self.splits.append(percent)

    async def stop_candidate(self, step: dict[str, Any], version: int) -> None:
        self.stopped.append(version)
        self.deployer.candidate = None


class FakeMetrics:
    """Cumulative /metrics documents per container URL, as the model servers keep them."""

    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}

    def add(
        self, url: str, requests: int, errors: int = 0, ms: float = 40.0, classes: dict[str, int] | None = None
    ) -> None:
        from backend.core.engines.ml.serving.metrics import LATENCY_BUCKETS_MS

        doc = self.docs.setdefault(
            url,
            {
                "instance": url,
                "started_at": datetime.now(UTC).timestamp(),
                "requests": 0,
                "errors": 0,
                "latency_hist": [0] * (len(LATENCY_BUCKETS_MS) + 1),
                "class_counts": {},
                "forwarded": 0,
                "forward_errors": 0,
            },
        )
        doc["requests"] += requests
        doc["errors"] += errors
        slot = next((i for i, bound in enumerate(LATENCY_BUCKETS_MS) if ms <= bound), len(LATENCY_BUCKETS_MS))
        doc["latency_hist"][slot] += requests
        for label, n in (classes or {}).items():
            doc["class_counts"][label] = doc["class_counts"].get(label, 0) + n

    def fetch(self, container: dict[str, Any], api_key: str) -> dict[str, Any]:
        from backend.core.features.monitoring.scrape import ScrapeError

        url = container.get("endpoint")
        if url not in self.docs:
            raise ScrapeError("down")
        return copy.deepcopy(self.docs[url])


@pytest.fixture
def env(trained: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    from backend.api.routes import evaluation, models, monitoring, rollouts
    from backend.core.features.deployment import deployments
    from backend.core.platform.config import settings
    from backend.dependencies import ship

    root = trained["root"]
    candidate_model = root / "var" / "models" / "training" / "2"
    if not candidate_model.exists():
        shutil.copytree(trained["model"], candidate_model)
    runs = _runs(trained)
    runs[0]["steps"].append(
        {
            "node_id": "train2",
            "name": "Train again",
            "type": "model_training",
            "status": "completed",
            "job_id": CANDIDATE_JOB,
            "outputs": {"model_path": str(candidate_model)},
        }
    )
    monkeypatch.setattr(settings, "RUNTIME_PATH", root / "var")
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [])
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", root / "var" / "data")
    monkeypatch.setattr(settings, "DEPLOY_NETWORK", "")
    deployer = FakeDeployer()
    traffic = FakeTraffic(deployer)
    monkeypatch.setattr(deployments, "get_deployer", lambda: deployer)
    url = f"sqlite+aiosqlite:///{tmp_path / 'runs.db'}"
    stores: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        stores["runs"] = RunStore(url)
        await stores["runs"].start()
        for run in runs:
            await stores["runs"].save(run)
        stores["registry"] = RegistryStore(url)
        stores["monitoring"] = MonitoringStore(url)
        stores["rollouts"] = RolloutStore(url)
        yield
        for store in stores.values():
            await store.close()

    app = FastAPI(lifespan=lifespan)

    @app.middleware("http")
    async def project(request: Request, call_next: Any) -> Any:
        request.state.project_id = request.headers.get("X-Project-Id") or VISION
        return await call_next(request)

    for module in (models, evaluation, monitoring, rollouts):
        app.include_router(module.router, prefix="/api/v1")
    app.dependency_overrides[ship.get_run_store] = lambda: stores["runs"]
    app.dependency_overrides[ship.get_registry] = lambda: stores["registry"]
    app.dependency_overrides[ship.get_monitoring_store_dep] = lambda: stores["monitoring"]
    app.dependency_overrides[ship.get_rollout_store_dep] = lambda: stores["rollouts"]
    app.dependency_overrides[ship.get_traffic] = lambda: traffic
    metrics = FakeMetrics()
    with TestClient(app) as client:

        def collector() -> MetricsCollector:
            deps = Deployments(stores["runs"], stores["registry"])
            return MetricsCollector(
                deps, EvaluationReports(stores["runs"], stores["registry"]), stores["monitoring"], fetch=metrics.fetch
            )

        def engine() -> RolloutEngine:
            deps = Deployments(stores["runs"], stores["registry"])
            return RolloutEngine(stores["rollouts"], deps, stores["registry"], stores["monitoring"], traffic)

        assert client.portal is not None
        yield {
            "client": client,
            "portal": client.portal,
            "stores": stores,
            "metrics": metrics,
            "deployer": deployer,
            "traffic": traffic,
            "collector": collector,
            "engine": engine,
            "trained": trained,
            "candidate_model": candidate_model,
        }


def _register(env: dict[str, Any]) -> None:
    client = env["client"]
    made = client.post(
        "/api/v1/models",
        json={"name": "colours", "task": "image_classification", "model_uri": str(env["trained"]["model"])},
    )
    assert made.status_code == 201, made.text
    again = client.post("/api/v1/models/colours/versions", json={"model_uri": str(env["candidate_model"])})
    assert again.status_code == 201 and again.json()["version"] == 2


# ---------------------------------------------------------------------------------------------------- monitoring


def test_metrics_before_any_traffic_are_empty_and_explained(env: dict[str, Any]) -> None:
    client = env["client"]
    body = client.get(f"{DEPLOYMENTS}/latest/metrics", params={"window": "1h"}).json()
    assert body["window"] == "1h" and len(body["latency_p95"]) == 60
    assert all(p["v"] is None for p in body["latency_p95"])
    tiles = {t["key"]: t for t in body["tiles"]}
    assert tiles["requests"]["value"] == 0 and tiles["error_rate"]["display"] == "—"
    # The model has an evaluation report, so class shares show the reference and drift waits for predictions.
    assert {c["label"] for c in body["classes"]} == {"red", "blue"} and body["drift"] == []
    assert "predictions" in tiles["inputs_drifting"]["detail"]
    assert client.get(f"{DEPLOYMENTS}/latest/metrics", params={"window": "2d"}).status_code == 422
    assert client.get(f"{DEPLOYMENTS}/{DEPLOY_ID}/metrics", headers=OTHER_HEADERS).status_code == 404
    assert client.get(f"{DEPLOYMENTS}/nope/alerts").status_code == 404


def test_collector_files_buckets_measures_drift_and_opens_and_resolves_alerts(env: dict[str, Any]) -> None:
    client, portal, metrics = env["client"], env["portal"], env["metrics"]
    _register(env)
    collector = env["collector"]()
    now = datetime.now(UTC)
    portal.call(collector.collect_once, now)  # unknown containers are remembered, nothing is counted
    metrics.add("http://localhost:49000", 60, errors=3, ms=40, classes={"red": 60})
    metrics.add("http://localhost:49001", 40, errors=2, ms=90, classes={"red": 40})
    portal.call(collector.collect_once, now)

    detail = client.get(f"{DEPLOYMENTS}/latest/metrics", params={"window": "1h"}).json()
    tiles = {t["key"]: t for t in detail["tiles"]}
    assert tiles["requests"]["value"] == 100 and tiles["requests"]["detail"] == "peak 100 per minute"
    assert tiles["error_rate"]["value"] == pytest.approx(0.05) and tiles["error_rate"]["status"] == "critical"
    assert tiles["latency_p95"]["status"] == "good"
    shares = {c["label"]: c for c in detail["classes"]}
    assert shares["red"]["current"] == 1.0 and shares["blue"]["current"] == 0.0
    assert detail["drift"][0]["input"] == "predicted class" and detail["drift"][0]["status"] == "critical"
    assert detail["banner_severity"] == "critical"

    alerts = client.get(f"{DEPLOYMENTS}/latest/alerts").json()["items"]
    messages = {a["message"].split(" ")[0]: a for a in alerts}
    assert messages["Error"]["status"] == "open" and messages["Drift"]["status"] == "open"
    assert messages["Drift"]["severity"] == "warning"

    # Ten minutes later without errors, the error-rate alert resolves; a Docker restart is recorded as an event.
    env["deployer"].restarts = 1
    metrics.add("http://localhost:49000", 1, ms=40, classes={"red": 1})
    portal.call(collector.collect_once, now + timedelta(minutes=10))
    alerts = client.get(f"{DEPLOYMENTS}/latest/alerts", params={"status": "resolved"}).json()["items"]
    assert {a["message"].split(" ")[0] for a in alerts} == {"Error", "Restarted"}
    assert client.get(f"{DEPLOYMENTS}/latest/alerts", headers=OTHER_HEADERS).status_code == 404

    dep = Deployments(env["stores"]["runs"], env["stores"]["registry"])
    assert portal.call(dep.served_version, VISION, portal.call(dep.step, VISION, DEPLOY_ID)) == ("colours", 1)


def test_alert_rules_default_replace_and_restore(env: dict[str, Any]) -> None:
    client = env["client"]
    rules = client.get(f"{DEPLOYMENTS}/{DEPLOY_ID}/alert-rules").json()
    assert {r["metric"] for r in rules} == {"error_rate", "latency_p95_ms", "drift_psi", "replica_restart"}
    assert all(r["rule_id"].startswith("rl_") for r in rules)
    options = client.get(f"{DEPLOYMENTS}/{DEPLOY_ID}/alert-rules/options").json()  # what the dialog's Add offers
    by_metric = {m["metric"]: m for m in options["metrics"]}
    assert set(by_metric) == {"error_rate", "latency_p95_ms", "drift_psi", "drift_mmd", "replica_restart"}
    assert by_metric["drift_psi"]["takes_feature"] and by_metric["latency_p95_ms"]["threshold"] == 200.0
    kept = next(r for r in rules if r["metric"] == "latency_p95_ms")
    new = [
        {**kept, "threshold": 120},
        {"metric": "error_rate", "threshold": 0.05, "for_minutes": 3, "severity": "warning", "enabled": False},
    ]
    saved = client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=new).json()
    assert len(saved) == 2 and kept["rule_id"] in {r["rule_id"] for r in saved}
    assert next(r for r in saved if r["metric"] == "latency_p95_ms")["threshold"] == 120
    negative = [{**kept, "threshold": -1}]
    assert client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=negative).status_code == 400
    # Values no check could meet, and one rule twice, are refused with the reason (ISS-0465).
    error_rule = new[1]
    for bad, reason in (
        ([{**error_rule, "threshold": 1}], "fraction"),
        ([{**kept, "for_minutes": 999999}], "history"),
        ([kept, {**kept, "rule_id": None, "threshold": 300}], "two warning rules"),
    ):
        refused = client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=bad)
        assert refused.status_code == 400 and reason in refused.text, refused.text
    escalation = [kept, {**kept, "rule_id": None, "severity": "critical", "threshold": 300}]
    assert client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=escalation).status_code == 200
    assert client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=[]).json()[0]["rule_id"]  # defaults again
    assert client.get(f"{DEPLOYMENTS}/{DEPLOY_ID}/alert-rules", headers=OTHER_HEADERS).status_code == 404


def test_collector_measures_input_drift_from_the_replicas_input_statistics(env: dict[str, Any]) -> None:
    import json

    from backend.core.features.monitoring import drift

    client, portal, metrics = env["client"], env["portal"], env["metrics"]
    reference = json.loads((env["trained"]["model"] / "input_reference.json").read_text())
    collector = env["collector"]()
    now = datetime.now(UTC)
    for url in ("http://localhost:49000", "http://localhost:49001"):
        metrics.add(url, 60, classes={"red": 60})
        # Every image far brighter than in training: all in the last brightness bin; vectors unlike the reference.
        metrics.docs[url]["input_hist"] = {
            name: [0] * len(edges) + [60] for name, edges in reference["bins"].items()
        }
        metrics.docs[url]["input_sample"] = [[1.0] * len(reference["sample"][0])] * 40
    portal.call(collector.collect_once, now)

    detail = client.get(f"{DEPLOYMENTS}/latest/metrics", params={"window": "1h"}).json()
    rows = {row["input"]: row for row in detail["drift"]}
    assert rows["brightness"]["measure"] == "psi" and rows["brightness"]["status"] == "critical"
    # The MMD needs drift.MIN_MMD_SAMPLE reference vectors; this model was trained on 7 images (test_input_drift.py).
    assert len(reference["sample"]) < drift.MIN_MMD_SAMPLE and drift.MMD_INPUT not in rows
    tiles = {t["key"]: t for t in detail["tiles"]}
    assert tiles["inputs_drifting"]["value"] >= 2 and tiles["inputs_drifting"]["status"] == "critical"


def test_a_drift_mmd_rule_needs_the_models_input_reference(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.monitoring import drift

    client = env["client"]
    mmd = [{"metric": "drift_mmd", "threshold": 0.05, "for_minutes": 30, "severity": "warning", "enabled": True}]
    # The image model was trained with an input reference (input_reference.json): the rule is kept (ISS-0167).
    saved = client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=mmd)
    assert saved.status_code == 200 and saved.json()[0]["metric"] == "drift_mmd"
    monkeypatch.setattr(drift, "input_reference", lambda model_uri: None)  # a language model, or an older model
    refused = client.put(f"{DEPLOYMENTS}/latest/alert-rules", json=mmd)
    assert refused.status_code == 400 and "input reference" in refused.json()["detail"]


# ------------------------------------------------------------------------------------------------------ rollouts


def _wait_current(client: TestClient, rollout_id: str) -> dict[str, Any]:
    for _ in range(50):
        body = client.get(f"/api/v1/rollouts/{rollout_id}").json()
        if any(s["status"] == "current" for s in body["stages"]) or body["summary"]["status"] == "failed":
            return dict(body)
        import time

        time.sleep(0.05)
    raise AssertionError("the candidate never started")


def test_rollout_advances_on_passing_guardrails_and_completes_into_production(env: dict[str, Any]) -> None:
    client, portal, traffic = env["client"], env["portal"], env["traffic"]
    _register(env)
    plan = {
        "candidate_version": 2,
        "strategy": "canary",
        "stages": [{"percent": 10, "soak_minutes": 0}, {"percent": 100, "soak_minutes": 0}],
    }
    assert client.post(f"{DEPLOYMENTS}/latest/rollouts", json={**plan, "candidate_version": 1}).status_code == 400
    assert client.post(f"{DEPLOYMENTS}/latest/rollouts", json={**plan, "candidate_version": 7}).status_code == 400
    bad_stages = {**plan, "stages": [{"percent": 50, "soak_minutes": 0}]}
    assert client.post(f"{DEPLOYMENTS}/latest/rollouts", json=bad_stages).status_code == 400
    started = client.post(f"{DEPLOYMENTS}/latest/rollouts", json=plan)
    assert started.status_code == 202, started.text
    rollout_id = started.json()["summary"]["rollout_id"]
    assert started.json()["stages"][0]["note"] == "Starting the candidate container"
    assert client.post(f"{DEPLOYMENTS}/latest/rollouts", json=plan).status_code == 409  # one at a time

    body = _wait_current(client, rollout_id)
    assert body["summary"]["candidate_percent"] == 10 and traffic.splits == [10]
    assert body["next_action"] == "promote" and body["next_percent"] == 100
    assert body["stages"][1]["note"] == "v1 kept 7 days"
    assert {g["status"] for g in body["guardrails"]} == {"watching"}  # no candidate requests yet

    # Enough healthy candidate requests: the controller moves to 100 %, then completes.
    monitoring = env["stores"]["monitoring"]
    now = datetime.now(UTC)
    minute = now.replace(second=0, microsecond=0)
    hist = [0] * 16
    hist[3] = 30  # 25-50 ms
    portal.call(monitoring.add_to_bucket, DEPLOY_ID, 2, minute, 30, 0, hist, {})
    portal.call(monitoring.add_to_bucket, DEPLOY_ID, 1, minute, 270, 1, hist, {})
    controller = RolloutController(env["engine"]())
    portal.call(controller.tick, now + timedelta(seconds=1))
    body = client.get(f"/api/v1/rollouts/{rollout_id}").json()
    assert body["summary"]["candidate_percent"] == 100 and body["next_action"] == "complete"
    assert {g["metric"]: g["status"] for g in body["guardrails"]}["error_rate"] in ("passing", "watching")
    tiles = {t["key"]: t for t in body["tiles"]}
    assert tiles["errors_candidate"]["detail"] == "0 of 30" and tiles["errors_baseline"]["detail"] == "1 of 270"
    series = client.get(f"/api/v1/rollouts/{rollout_id}/metrics").json()
    assert series["metric"] == "latency_p95_ms" and any(p["v"] for p in series["candidate"])
    assert client.get(f"/api/v1/rollouts/{rollout_id}/metrics", params={"metric": "x"}).status_code == 422

    done = client.post(f"/api/v1/rollouts/{rollout_id}/promote").json()
    assert done["summary"]["status"] == "completed" and done["next_action"] is None
    assert client.get("/api/v1/models").json()[0]["production_version"] == 2
    assert client.post(f"/api/v1/rollouts/{rollout_id}/pause").status_code == 409
    page = client.get(f"{DEPLOYMENTS}/{DEPLOY_ID}/rollouts").json()
    assert [r["rollout_id"] for r in page["items"]] == [rollout_id] and page["next_cursor"] is None
    assert client.get(f"/api/v1/rollouts/{rollout_id}", headers=OTHER_HEADERS).status_code == 404
    assert client.get(f"{DEPLOYMENTS}/{DEPLOY_ID}/rollouts", headers=OTHER_HEADERS).status_code == 404


def test_rollout_pause_resume_and_automatic_rollback(env: dict[str, Any]) -> None:
    client, portal, traffic = env["client"], env["portal"], env["traffic"]
    _register(env)
    started = client.post(f"{DEPLOYMENTS}/latest/rollouts", json={"candidate_version": 2, "strategy": "canary"})
    rollout_id = started.json()["summary"]["rollout_id"]
    body = _wait_current(client, rollout_id)
    assert [s["percent"] for s in body["stages"]] == [10, 25, 50, 100]
    assert client.post(f"/api/v1/rollouts/{rollout_id}/pause").json()["summary"]["status"] == "paused"
    assert client.post(f"/api/v1/rollouts/{rollout_id}/pause").status_code == 409
    assert client.post(f"/api/v1/rollouts/{rollout_id}/resume").json()["summary"]["status"] == "running"
    assert client.post(f"/api/v1/rollouts/{rollout_id}/jump").status_code == 422

    # The candidate fails half its requests for longer than rollback_after_minutes: rolled back automatically.
    later = datetime.now(UTC) + timedelta(minutes=11)
    hist = [0] * 16
    hist[3] = 40
    portal.call(
        env["stores"]["monitoring"].add_to_bucket,
        DEPLOY_ID,
        2,
        later.replace(second=0, microsecond=0),
        40,
        20,
        hist,
        {},
    )
    portal.call(RolloutController(env["engine"]()).tick, later)
    body = client.get(f"/api/v1/rollouts/{rollout_id}").json()
    assert body["summary"]["status"] == "rolled_back" and body["summary"]["candidate_percent"] == 0
    assert body["stages"][0]["note"].startswith("Rolled back automatically: Error rate")
    # ISS-0269: the stage it stopped in is "stopped", not "current · 0 m of 2 h"
    assert body["stages"][0]["status"] == "stopped" and body["stages"][0]["elapsed_minutes"] is None
    assert traffic.splits[-1] == 0 and traffic.stopped == [2]
    alerts = client.get(f"{DEPLOYMENTS}/latest/alerts").json()["items"]
    assert any("rolled back automatically" in a["message"] for a in alerts)
    assert client.get("/api/v1/models").json()[0]["production_version"] != 2


def test_rollout_cut_off_by_a_restart_fails(env: dict[str, Any]) -> None:
    portal = env["portal"]
    _register(env)
    store: RolloutStore = env["stores"]["rollouts"]
    fields = {
        "project_id": VISION,
        "deployment_id": DEPLOY_ID,
        "model_name": "colours",
        "baseline_version": 1,
        "candidate_version": 2,
        "strategy": "blue_green",
        "status": "running",
        "candidate_percent": 0,
        "guardrails": [],
        "rollback_after_minutes": 10,
        "rollback_notifies_team": True,
        "keep_baseline_days": 7,
        "started_by": None,
    }
    began = datetime.now(UTC) - START_GRACE - timedelta(minutes=1)  # older than another process could be starting it
    made = portal.call(store.create, fields, [{"percent": 100, "soak_minutes": 0}], began)
    portal.call(RolloutController(env["engine"]()).tick, datetime.now(UTC))
    after = portal.call(store.get, made["rollout_id"])
    assert after["status"] == "failed" and "restarted" in after["stages"][0]["note"]


# ---------------------------------------------------------------------------------------------------------- PDFs


def test_evaluation_report_and_model_card_export_as_pdf(env: dict[str, Any]) -> None:
    client = env["client"]
    report = client.get(f"/api/v1/evaluation/reports/{EVAL_ID}/pdf")
    assert report.status_code == 200 and report.headers["content-type"] == "application/pdf"
    assert report.content.startswith(b"%PDF") and len(report.content) > 2000
    assert client.get(f"/api/v1/evaluation/reports/{EVAL_ID}/pdf", headers=OTHER_HEADERS).status_code == 404
    _register(env)
    card = client.get("/api/v1/models/colours/versions/1/card.pdf")
    assert card.status_code == 200 and card.content.startswith(b"%PDF")
    assert 'filename="colours-v1-card.pdf"' in card.headers["content-disposition"]
    assert client.get("/api/v1/models/colours/versions/9/card.pdf").status_code == 404
