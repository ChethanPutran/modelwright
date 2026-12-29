"""The vLLM runtime without a GPU: which models it takes, the image's files, what the step and Kubernetes get, and its
server in front of a fake vLLM."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from first_party_plugins import without_plugin_entries
from modelwright_serving_pro.vllm import VLLM, VLLM_VERSION, check

from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.deploy import DeploymentError, build_context
from backend.core.engines.ml.serving.metrics import server_metrics_source
from backend.core.engines.ml.serving.runtimes import (
    SERVING_RUNTIMES,
    UnknownRuntimeError,
    runtime_arguments,
    serving_runtime,
)
from backend.core.features.deployment.kubernetes import render_manifests
from backend.core.features.rollouts.traffic import DockerTraffic, TrafficError
from backend.core.pipeline.engine.job_builder import StepSettingsError, build_job
from backend.core.pipeline.engine.stage_catalog import stage_catalog


def _model(folder: Path, architecture: str = "GPT2LMHeadModel", **files: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content))
    return folder


# --- the models -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "GPT2LMHeadModel"])
def test_text_models_are_taken_also_pruned_or_in_half_precision(tmp_path: Path, architecture: str) -> None:
    assert check(_model(tmp_path / "plain", architecture)) == ""
    for fmt in ("pruned", "half_precision"):
        assert check(_model(tmp_path / fmt, architecture, optimization={"format": fmt})) == ""


def test_other_models_are_refused_with_the_reason(tmp_path: Path) -> None:
    assert "BertForMaskedLM" in check(_model(tmp_path / "bert", "BertForMaskedLM"))
    assert "quantized" in check(_model(tmp_path / "int8", optimization={"format": "quantized_state_dict"}))
    (tmp_path / "empty").mkdir()
    assert "config.json" in check(tmp_path / "empty")
    with pytest.raises(DeploymentError, match="cannot serve this model: it takes models that write text"):
        build_context(str(tmp_path / "bert"), tmp_path / "ctx", gpu=True, runtime="vllm")


def test_the_image_holds_the_model_the_server_and_the_policy_layer(tmp_path: Path) -> None:
    model = _model(tmp_path / "model")
    (model / "checkpoints").mkdir()
    ctx = build_context(str(model), tmp_path / "ctx", gpu=True, runtime="vllm")
    assert {p.name for p in ctx.iterdir()} == {"Dockerfile", ".dockerignore", "server.py", "server_metrics.py", "model"}
    assert [p.name for p in (ctx / "model").iterdir()] == ["config.json"]
    dockerfile = (ctx / "Dockerfile").read_text()
    assert f"vllm/vllm-openai:v{VLLM_VERSION}" in dockerfile and '"--port", "8000"' in dockerfile
    assert "USER model" in dockerfile


# --- the step, the form and Kubernetes ------------------------------------------------------------------------------


def test_the_step_hands_over_the_runtime_and_its_settings() -> None:
    config = DeploymentConfig(
        serving_framework="vllm", gpu=True, gpu_count=2, memory_limit="16g", serving_max_length=4096
    )
    assert runtime_arguments(config) == {
        "runtime": "vllm",
        "runtime_options": {
            "serving_max_length": 4096, "serving_gpu_share": 0.9, "serving_dtype": "auto", "gpu_count": 2,
        },
    }  # fmt: skip
    assert runtime_arguments(DeploymentConfig()) == {}


def test_settings_that_do_not_fit_are_refused_before_a_build() -> None:
    with pytest.raises(ValueError, match="Use GPUs"):
        runtime_arguments(DeploymentConfig(serving_framework="vllm"))
    with pytest.raises(ValueError, match="this machine or on Kubernetes"):
        runtime_arguments(DeploymentConfig(serving_framework="vllm", gpu=True, deployment_target="sagemaker"))
    with pytest.raises(UnknownRuntimeError, match="'triton' is not available"):
        runtime_arguments(DeploymentConfig(serving_framework="triton"))


@pytest.mark.parametrize(
    ("settings", "field"),
    [({}, "gpu"), ({"gpu": True}, "memory_limit"), ({"gpu": True, "memory_limit": "7000m"}, "memory_limit")],
)
def test_a_run_is_refused_before_its_first_step_naming_the_setting(settings: dict[str, Any], field: str) -> None:
    with pytest.raises(StepSettingsError) as refused:
        build_job("deployment", {"serving_framework": "vllm", **settings}, "Serve")
    assert [name for name, _ in refused.value.problems] == [field]
    assert build_job("deployment", {"serving_framework": "vllm", "gpu": True, "memory_limit": "8g"}) is not None


def _serving_field() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stage = next(s for s in stage_catalog() if s["id"] == "deployment")
    return next(f for f in stage["fields"] if f["key"] == "serving_framework"), stage["advancedFields"]


def test_the_form_offers_vllm_and_shows_its_settings_only_then() -> None:
    field, advanced = _serving_field()
    assert not next(o for o in field["options"] if o["value"] == "vllm").get("disabled")
    length = next(f for f in advanced if f["key"] == "serving_max_length")
    assert length["showWhen"] == {"serving_framework": ["vllm"]}


def test_without_the_plugin_the_form_and_the_step_name_it() -> None:
    with without_plugin_entries("serving_runtime"):
        field, advanced = _serving_field()
        option = next(o for o in field["options"] if o["value"] == "vllm")
        assert option["disabled"] and "Fast serving plugin" in option["note"]
        assert not [f for f in advanced if f["key"].startswith("serving_")]
        with pytest.raises(UnknownRuntimeError, match="Fast serving plugin"):
            serving_runtime("vllm")
    assert SERVING_RUNTIMES["vllm"] is VLLM


def test_kubernetes_gives_it_time_shared_memory_and_its_settings() -> None:
    docs = render_manifests("abc-123", "img", gpu=1, runtime=VLLM, runtime_options={"gpu_count": 1})
    pod = next(d for d in docs if d["kind"] == "Deployment")["spec"]["template"]["spec"]
    [container] = pod["containers"]
    assert (
        container["startupProbe"]["failureThreshold"] * container["startupProbe"]["periodSeconds"] >= VLLM.start_seconds
    )
    assert {"name": "RUNTIME_OPTIONS", "value": '{"gpu_count": 1}'} in container["env"]
    assert container["volumeMounts"] == [{"name": "shm", "mountPath": "/dev/shm"}]
    assert pod["volumes"][0]["emptyDir"] == {"medium": "Memory", "sizeLimit": "2Gi"}
    plain = next(d for d in render_manifests("abc-123", "img") if d["kind"] == "Deployment")["spec"]["template"]["spec"]
    assert "volumes" not in plain and "volumeMounts" not in plain["containers"][0]


def test_a_rollout_is_refused() -> None:
    with pytest.raises(TrafficError, match="Rollouts are not available"):
        DockerTraffic(None).check({"settings": {"serving_framework": "vllm"}})  # type: ignore[arg-type]


# --- its server -----------------------------------------------------------------------------------------------------


def _load(name: str, source: str, folder: Path) -> ModuleType:
    (folder / f"{name}.py").write_text(source)
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Vllm:
    """Answers like vLLM; keeps the requests it got."""

    def __init__(self) -> None:
        self.ready = True
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200 if self.ready else 503)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "modelwright", "max_model_len": 128}]})
        body = json.loads(request.content)
        self.bodies.append(body)
        if body.get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=b"data: a\n\ndata: [DONE]\n\n"
            )
        if body.get("prompt") == "too long":
            return httpx.Response(400, json={"error": {"message": "longer than the maximum"}})
        return httpx.Response(200, json={"choices": [{"text": " world"}], "usage": {"completion_tokens": 1}})


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, _Vllm, ModuleType]]:
    monkeypatch.setenv("MODEL_DIR", str(_model(tmp_path / "model")))
    monkeypatch.setenv("API_KEY", "the-key")
    monkeypatch.setenv("RUNTIME_OPTIONS", json.dumps({"serving_max_length": 64, "gpu_count": 2}))
    _load("server_metrics", server_metrics_source(), tmp_path)
    module = _load("vllm_server", VLLM.server, tmp_path)
    module.command = lambda: ["sleep", "60"]  # type: ignore[attr-defined]
    fake = _Vllm()
    with TestClient(module.app, headers={"X-API-Key": "the-key"}) as client:
        module.app.state.client = httpx.AsyncClient(base_url="http://vllm", transport=httpx.MockTransport(fake))
        yield client, fake, module
    for name in ("server_metrics", "vllm_server"):
        sys.modules.pop(name, None)


def test_the_platforms_own_routes(served: tuple[TestClient, _Vllm, ModuleType]) -> None:
    client, fake, _ = served
    answer = client.post("/generate", json={"prompt": "hello", "max_new_tokens": 3}).json()
    assert answer["text"] == "hello world" and answer["completion"] == " world" and answer["tokens"] == 1
    assert fake.bodies[0]["max_tokens"] == 3
    many = client.post("/predict", json={"inputs": ["a", "b"], "parameters": {"temperature": 0}}).json()
    assert [p["text"] for p in many["predictions"]] == ["a world", "b world"]
    assert client.post("/predict", json={"inputs": ["a"], "parameters": {"top_p": 7}}).status_code == 422
    refused = client.post("/generate", json={"prompt": "too long"})
    assert refused.status_code == 400 and "maximum" in refused.json()["detail"]
    assert client.get("/info").json()["max_length"] == 128


def test_the_openai_routes_stream_and_accept_any_model_name(served: tuple[TestClient, _Vllm, ModuleType]) -> None:
    client, fake, _ = served
    body = {"model": "gpt-9", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    answer = client.post("/v1/chat/completions", json=body)
    assert answer.text == "data: a\n\ndata: [DONE]\n\n" and "event-stream" in answer.headers["content-type"]
    assert fake.bodies[-1]["model"] == "modelwright" and fake.bodies[-1]["messages"] == body["messages"]
    assert client.post("/v1/completions", content=b"no json").status_code == 400
    assert client.get("/metrics").json()["requests"] >= 1  # counted like every prediction


def test_keys_are_checked_and_health_waits_for_vllm(served: tuple[TestClient, _Vllm, ModuleType]) -> None:
    client, fake, _ = served
    assert client.post("/v1/completions", json={}, headers={"X-API-Key": "wrong"}).status_code == 401
    bearer = {"X-API-Key": "", "Authorization": "Bearer the-key"}
    assert client.get("/v1/models", headers=bearer).status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    fake.ready = False
    assert client.get("/health").status_code == 503


def test_vllm_is_started_with_the_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "RUNTIME_OPTIONS", json.dumps({"serving_max_length": 64, "gpu_count": 2, "serving_dtype": "float16"})
    )
    _load("server_metrics", server_metrics_source(), tmp_path)
    try:
        args = _load("vllm_server", VLLM.server, tmp_path).command()  # type: ignore[attr-defined]
    finally:
        for name in ("server_metrics", "vllm_server"):
            sys.modules.pop(name, None)
    settings = dict(zip(args[3::2], args[4::2], strict=True))
    assert settings["--host"] == "127.0.0.1" and settings["--tensor-parallel-size"] == "2"
    assert settings["--max-model-len"] == "64" and settings["--dtype"] == "float16"
