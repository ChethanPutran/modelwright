"""Pieces of monitoring and rollouts without stores: counters, histograms, PSI, plans and the model server's split."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.engines.ml.serving.metrics import LATENCY_BUCKETS_MS, server_metrics_source
from backend.core.features.monitoring import histogram
from backend.core.features.monitoring.scrape import CounterTracker
from backend.core.features.rollouts import plans
from backend.core.features.rollouts.guardrails import check

SLOTS = len(LATENCY_BUCKETS_MS) + 1


def _doc(instance: str, requests: int, errors: int = 0, started: float = 1000.0) -> dict:
    hist = [0] * SLOTS
    hist[2] = requests
    return {
        "instance": instance,
        "started_at": started,
        "requests": requests,
        "errors": errors,
        "latency_hist": hist,
        "class_counts": {"a": requests},
        "forward_errors": 0,
    }


def test_counter_tracker_takes_differences_and_notices_restarts() -> None:
    tracker = CounterTracker(fresh_seconds=120)
    assert tracker.increment("c", _doc("i1", 50, started=0), now=10_000) is None  # old container: only remembered
    inc = tracker.increment("c", _doc("i1", 80, errors=2, started=0), now=10_060)
    assert inc is not None and inc["requests"] == 30 and inc["errors"] == 2 and inc["latency_hist"][2] == 30
    assert inc["class_counts"] == {"a": 30}
    restarted = tracker.increment("c", _doc("i2", 5, started=10_100), now=10_120)
    assert restarted is not None and restarted["requests"] == 5  # a new instance: its totals are the increment
    fresh = tracker.increment("new", _doc("i3", 7, started=10_100), now=10_120)
    assert fresh is not None and fresh["requests"] == 7  # started within the fresh window: counted
    tracker.keep_only({"new"})
    assert tracker.increment("c", _doc("i2", 9, started=0), now=20_000) is None


def test_histogram_percentiles_and_psi() -> None:
    hist = histogram.empty()
    hist[0] = 50  # 0-5 ms
    hist[4] = 50  # 50-75 ms
    assert histogram.percentile(hist, 0.5) == 5.0
    assert histogram.percentile(hist, 0.95) == pytest.approx(72.5)
    assert histogram.percentile(histogram.empty(), 0.5) is None
    overflow = histogram.empty()
    overflow[-1] = 3
    assert histogram.percentile(overflow, 0.95) == LATENCY_BUCKETS_MS[-1]
    assert histogram.merge([hist, hist, [1, 2]])[0] == 100  # a histogram of another length is skipped
    assert histogram.psi({"a": 50, "b": 50}, {"a": 50, "b": 50}) == 0
    assert histogram.psi({"a": 50, "b": 50}, {"a": 90, "b": 10}) > 0.25


def test_plans_validate_stages_and_guardrails() -> None:
    assert [s["percent"] for s in plans.stages_for("canary", None)] == [10, 25, 50, 100]
    assert plans.stages_for("blue_green", None) == [{"percent": 100, "soak_minutes": 0}]
    for bad in (
        [{"percent": 50, "soak_minutes": 1}],
        [{"percent": 50, "soak_minutes": 1}, {"percent": 40, "soak_minutes": 1}],
    ):
        with pytest.raises(plans.RolloutPlanError):
            plans.stages_for("canary", bad)
    with pytest.raises(plans.RolloutPlanError):
        plans.guardrails_for([{"metric": "accuracy", "limit": 1}])
    feedback = check({"metric": "accuracy_on_feedback", "limit": 0.9, "min_samples": 100}, [], 4)
    assert feedback["status"] == "watching" and feedback["candidate_value"] is None
    hist = histogram.empty()
    hist[3] = 40
    buckets = [{"requests": 40, "errors": 4, "latency_hist": hist, "bucket_start": None}]
    failing = check({"metric": "error_rate", "limit": 0.01, "min_samples": None}, buckets, 4)
    assert failing["status"] == "failing" and failing["detail"] == "v4 10.0% vs limit 1.0%"
    assert check({"metric": "latency_p95_ms", "limit": 120, "min_samples": 50}, buckets, 4)["status"] == "watching"


@pytest.fixture
def server_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "server_metrics.py").write_text(server_metrics_source(), encoding="utf-8")
    monkeypatch.setenv("ROUTING_TOKEN", "secret")
    monkeypatch.setenv("FORWARD_TIMEOUT_SECONDS", "1")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("server_metrics", None)
    module = importlib.import_module("server_metrics")
    yield module
    sys.modules.pop("server_metrics", None)


def test_model_server_split_sends_exact_shares_and_serves_locally_when_the_candidate_is_down(server_metrics) -> None:
    routing = server_metrics.Routing()
    routing.set("http://cand:8000", 10)
    picks = [routing.pick() for _ in range(100)]
    assert picks.count("http://cand:8000") == 10 and picks[:9] == [None] * 9

    app = FastAPI()
    server_metrics.install(app)

    @app.post("/predict")
    def predict() -> dict:
        return {"predictions": []}

    client = TestClient(app)
    assert client.put("/_routing", json={"candidate_url": None, "percent": 0}).status_code == 403
    headers = {"X-Routing-Token": "secret"}
    assert client.put("/_routing", json={"percent": 101}, headers=headers).status_code == 422
    unreachable = "http://127.0.0.1:9"  # discard port: the connection is refused
    assert client.put("/_routing", json={"candidate_url": unreachable, "percent": 100}, headers=headers).json() == {
        "candidate_url": unreachable,
        "percent": 100,
    }
    assert client.post("/predict", json={}).status_code == 200  # the forward failed, so it was served here
    metrics = client.get("/metrics").json()
    assert metrics["forwarded"] == 1 and metrics["forward_errors"] == 1 and metrics["requests"] == 1


def test_one_slow_request_does_not_open_a_latency_alert() -> None:
    import asyncio
    from datetime import UTC, datetime

    from backend.core.features.monitoring import alerts, histogram

    slow = [0] * len(histogram.empty())
    slow[-2] = 1  # one request in a slow bin

    class Store:
        def __init__(self, requests: int) -> None:
            self.requests = requests

        async def buckets(self, deployment_id: str, since: datetime) -> list[dict[str, object]]:
            hist = [0] * len(slow)
            hist[-2] = self.requests
            return [{"requests": self.requests, "errors": 0, "latency_hist": hist}]

    rule = {"metric": "latency_p95_ms", "threshold": 200.0, "for_minutes": 10}
    now = datetime.now(UTC)
    few = asyncio.run(alerts._breach(Store(1), "d", rule, now))  # type: ignore[arg-type]
    many = asyncio.run(alerts._breach(Store(alerts.MIN_LATENCY_REQUESTS), "d", rule, now))  # type: ignore[arg-type]
    assert few == (False, "") and many[0] is True and "requests)" in many[1]
