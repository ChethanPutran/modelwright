"""Serving policy (D26 §5, ISS-0548): body size, API keys, rate limit, concurrency, timeout and CORS enforced by the
``server_metrics`` module every model server image contains, and the settings that feed it. No Docker: the module is
imported from its template and run on a test app."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.engines.ml.serving.config import DeploymentConfig, serving_policy
from backend.core.engines.ml.serving.metrics import server_metrics_source
from backend.core.features.deployment import kubernetes as k8s

TOKEN = {"X-Routing-Token": "routing-secret-0123"}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@pytest.fixture
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Import a fresh ``server_metrics`` with the given environment; returns ``(module, client)``."""
    (tmp_path / "server_metrics.py").write_text(server_metrics_source(), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("ROUTING_TOKEN", TOKEN["X-Routing-Token"])

    def make(policy: dict[str, Any] | None = None, api_key: str = "", delay: float = 0.0):
        for name in ("POLICY_JSON", "API_KEY"):
            monkeypatch.delenv(name, raising=False)
        if policy is not None:
            monkeypatch.setenv("POLICY_JSON", json.dumps(policy))
        if api_key:
            monkeypatch.setenv("API_KEY", api_key)
        sys.modules.pop("server_metrics", None)
        module = importlib.import_module("server_metrics")
        app = FastAPI()
        module.install(app)

        @app.get("/health")
        def health() -> dict[str, str]:
            return {"status": "ok"}

        @app.post("/predict")
        async def predict() -> dict[str, list[int]]:
            await asyncio.sleep(delay)
            return {"predictions": []}

        return module, TestClient(app)

    yield make
    sys.modules.pop("server_metrics", None)


def test_the_defaults_change_nothing(load) -> None:
    _, client = load()
    assert client.post("/predict").status_code == 200
    assert client.get("/metrics").json()["rejected"] == {}


def test_keys_are_checked_by_hash_and_counted(load) -> None:
    _, client = load({"keys": [{"id": "k1", "hash": _hash("alice-key")}, {"id": "k2", "hash": _hash("bob-key")}]})
    assert client.get("/health").status_code == 200  # never needs a key
    assert client.post("/predict").status_code == 401
    assert client.post("/predict", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", headers={"X-API-Key": "alice-key"}).status_code == 200
    assert client.post("/predict", headers={"Authorization": "Bearer bob-key"}).status_code == 200
    metrics = client.get("/metrics", headers={"X-API-Key": "alice-key"}).json()
    assert metrics["rejected"] == {"401": 2}
    assert metrics["keys"]["k1"]["requests"] == 2 and metrics["keys"]["k2"]["requests"] == 1
    assert metrics["keys"]["k2"]["last_used_at"] > 0


def test_an_expired_key_is_refused_and_the_legacy_key_still_works(load) -> None:
    _, client = load({"keys": [{"id": "old", "hash": _hash("k"), "expires_at": time.time() - 5}]}, api_key="legacy")
    assert client.post("/predict", headers={"X-API-Key": "k"}).status_code == 401
    assert client.post("/predict", headers={"X-API-Key": "legacy"}).status_code == 200
    assert client.get("/metrics", headers={"X-API-Key": "legacy"}).json()["keys"]["deployment"]["requests"] == 2


def test_the_rate_limit_is_a_token_bucket_per_key(load) -> None:
    module, client = load(
        {
            "keys": [
                {"id": "a", "hash": _hash("a")},
                {"id": "b", "hash": _hash("b"), "rate_limit_per_minute": 600},
            ],
            "rate_limit_per_minute": 60,
            "rate_limit_burst": 2,
        }
    )
    clock = [1000.0]
    module.NOW = lambda: clock[0]
    a, b = {"X-API-Key": "a"}, {"X-API-Key": "b"}
    assert [client.post("/predict", headers=a).status_code for _ in range(3)] == [200, 200, 429]
    refused = client.post("/predict", headers=a)
    assert refused.status_code == 429 and refused.headers["retry-after"] == "1"
    assert client.post("/predict", headers=b).status_code == 200  # b has its own bucket and a higher rate
    clock[0] += 1.0  # one token back at 60 a minute
    assert client.post("/predict", headers=a).status_code == 200
    assert client.post("/predict", headers=a).status_code == 429
    assert client.get("/health").status_code == 200 and client.get("/metrics", headers=a).status_code == 200  # exempt


def test_a_body_over_the_limit_is_413(load) -> None:
    _, client = load({"max_body_mb": 1})
    assert client.post("/predict", content=b"x" * 1024).status_code == 200
    assert client.post("/predict", content=b"x" * (1024 * 1024 + 1)).status_code == 413


def test_a_slow_request_is_504_at_the_limit_not_when_the_model_finishes(load) -> None:
    import socket
    import urllib.error
    import urllib.request

    import uvicorn

    module, client = load({"request_timeout_s": 1}, delay=4.0)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    try:
        started = time.time()
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/predict", data=b"{}"), timeout=10)
        seconds = time.time() - started
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert caught.value.code == 504 and seconds < 2.5
    assert module.POLICY.snapshot()["rejected"] == {"504": 1}


def test_requests_beyond_the_concurrency_and_queue_are_503(load) -> None:
    import httpx

    module, client = load({"max_concurrent": 1, "queue_limit": 1, "request_timeout_s": 30}, delay=0.6)

    async def run() -> list[int]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://t") as http:
            tasks = []
            for _ in range(3):  # one runs, one waits in the queue, one is over the limit
                tasks.append(asyncio.ensure_future(http.post("/predict")))
                await asyncio.sleep(0.15)
            return [(await task).status_code for task in tasks]

    assert sorted(asyncio.run(run())) == [200, 200, 503]
    snapshot = module.POLICY.snapshot()
    assert snapshot["in_flight"] == 0 and snapshot["queued"] == 0 and snapshot["rejected"] == {"503": 1}


def test_cors_headers_only_for_the_allowed_origins(load) -> None:
    _, client = load({"cors_origins": ["https://app.example.com"]})
    allowed = client.post("/predict", headers={"Origin": "https://app.example.com"})
    assert allowed.headers["access-control-allow-origin"] == "https://app.example.com"
    assert (
        "access-control-allow-origin" not in client.post("/predict", headers={"Origin": "https://evil.example"}).headers
    )
    preflight = client.options("/predict", headers={"Origin": "https://app.example.com"})
    assert preflight.status_code == 204 and "x-api-key" in preflight.headers["access-control-allow-headers"]
    _, none = load()
    assert "access-control-allow-origin" not in none.post("/predict", headers={"Origin": "https://x"}).headers


def test_the_policy_is_replaced_while_running_with_the_routing_token(load) -> None:
    _, client = load({"keys": [{"id": "k1", "hash": _hash("one")}]})
    assert client.put("/_policy", json={}).status_code == 403
    assert client.get("/_policy").status_code == 403
    assert client.put("/_policy", json={"keys": "no"}, headers=TOKEN).status_code == 422
    assert client.post("/predict", headers={"X-API-Key": "one"}).status_code == 200
    new = {"keys": [{"id": "k2", "hash": _hash("two"), "prefix": "two"}], "max_body_mb": 2}
    state = client.put("/_policy", json=new, headers=TOKEN).json()
    assert state["keys"] == [{"id": "k2", "prefix": "two"}] and state["max_body_mb"] == 2  # never the hashes
    assert client.post("/predict", headers={"X-API-Key": "one"}).status_code == 401  # revoked without a restart
    assert client.post("/predict", headers={"X-API-Key": "two"}).status_code == 200


def test_the_settings_become_the_policy_and_the_manifest_secret() -> None:
    config = DeploymentConfig(rate_limit_per_minute=120, max_concurrent=4, cors_origins=["*"], max_body_mb=3)
    policy = serving_policy(config)
    assert policy == {
        "require_key": False,
        "rate_limit_per_minute": 120,
        "rate_limit_burst": 20,
        "max_concurrent": 4,
        "queue_limit": 32,
        "request_timeout_s": 60,
        "max_body_mb": 3,
        "cors_origins": ["*"],
        "store_inputs": False,
        "store_inputs_sample_rate": 0.1,
    }
    docs = k8s.render_manifests("0f9e8d7c-6b5a-4321-9876-543210fedcba", "img:1", policy=policy)
    secret = next(d for d in docs if d["kind"] == "Secret")
    assert json.loads(secret["stringData"]["POLICY_JSON"]) == policy
    for bad in ({"rate_limit_per_minute": -1}, {"max_body_mb": 0}, {"request_timeout_s": 4000}):
        with pytest.raises(ValueError):
            DeploymentConfig(**bad)
