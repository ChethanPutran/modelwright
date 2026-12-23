"""Deploy runner (ISS-0028): the API reaches Docker only through a token-protected runner process (no Docker here)."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from backend.core.engines.ml.serving import deploy as serving
from backend.core.engines.ml.serving.deploy import DeploymentError
from backend.core.features.deployment import deployer as deployer_module
from backend.core.features.deployment.deployer import LocalDeployer, RunnerDeployer, get_deployer
from backend.core.features.deployment.runner import app
from backend.core.platform.config import settings

TOKEN = "test-runner-token-0123456789"
DEPLOYMENT_ID = "0f9e8d7c-6b5a-4321-9876-543210fedcba"


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "RUNTIME_PATH", tmp_path)
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_TOKEN", TOKEN)
    port = _port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def _model(tmp_path: Path) -> str:
    model = tmp_path / "models" / "m1"
    model.mkdir(parents=True, exist_ok=True)
    return str(model)


def test_deploy_streams_progress_then_the_result(runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_deploy(model_path: str, deployment_id: str, context_root: Path, **kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs, model_path=model_path, context_root=context_root)
        kwargs["report"](10, "Building image")
        kwargs["report"](80, "Waiting for health")
        return {"endpoint": "http://localhost:9999", "containers": [], "image": "img:latest"}

    monkeypatch.setattr(serving, "deploy_model", fake_deploy)
    progress: list[tuple[float | None, str]] = []
    result = RunnerDeployer(runner, TOKEN).deploy(
        _model(tmp_path),
        DEPLOYMENT_ID,
        tmp_path / "ignored",
        lambda p, m: progress.append((p, m)),
        lambda: False,
        replicas=2,
        host_port=None,
        memory_limit="1g",
        cpus=1.0,
        bind_address="127.0.0.1",
        api_key="k",
    )
    assert result["endpoint"] == "http://localhost:9999"
    assert progress == [(10, "Building image"), (80, "Waiting for health")]
    assert seen["replicas"] == 2 and seen["api_key"] == "k" and seen["memory_limit"] == "1g"
    # The runner picks the build-context folder itself; the caller's path is not trusted, only the project it names.
    assert seen["context_root"] == (tmp_path / "data" / "deployments" / "default").resolve()


def test_the_runner_builds_in_the_folder_of_the_deployments_project(
    runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ISS-0416: the API sends the project of its build-context root; the runner builds in that project's folder."""
    from backend.core.features.deployment.deployer import deployment_root

    seen: dict[str, Any] = {}

    def fake_deploy(model_path: str, deployment_id: str, context_root: Path, **kwargs: Any) -> dict[str, Any]:
        seen["context_root"] = context_root
        return {"endpoint": "http://localhost:9999", "containers": [], "image": "img:latest"}

    monkeypatch.setattr(serving, "deploy_model", fake_deploy)
    for project in ("p_0000000000aa", "vision-experiments"):
        RunnerDeployer(runner, TOKEN).deploy(
            _model(tmp_path), DEPLOYMENT_ID, deployment_root(project), lambda p, m: None, lambda: False
        )
        assert seen["context_root"] == (tmp_path / "data" / "deployments" / project).resolve()


def test_wrong_token_and_paths_outside_the_runtime_folder_are_refused(runner: str, tmp_path: Path) -> None:
    with pytest.raises(DeploymentError, match="401"):
        RunnerDeployer(runner, "wrong").list_deployments()
    with pytest.raises(DeploymentError, match="422"):
        RunnerDeployer(runner, TOKEN).deploy("/etc", DEPLOYMENT_ID, tmp_path, lambda p, m: None, lambda: False)
    with pytest.raises(DeploymentError, match="422"):
        RunnerDeployer(runner, TOKEN).deploy(_model(tmp_path), "../../x", tmp_path, lambda p, m: None, lambda: False)
    with pytest.raises(DeploymentError, match="422"):
        RunnerDeployer(runner, TOKEN).deploy(
            _model(tmp_path), DEPLOYMENT_ID, tmp_path, lambda p, m: None, lambda: False, replicas=50
        )


def test_failures_in_the_runner_reach_the_caller(runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise DeploymentError("Docker is not running")

    monkeypatch.setattr(serving, "deploy_model", broken)
    with pytest.raises(DeploymentError, match="Docker is not running"):
        RunnerDeployer(runner, TOKEN).deploy(
            _model(tmp_path), DEPLOYMENT_ID, tmp_path, lambda p, m: None, lambda: False
        )


def test_list_and_remove_go_through_the_runner(runner: str, monkeypatch: pytest.MonkeyPatch) -> None:
    removed: list[tuple[str, bool]] = []
    monkeypatch.setattr(serving, "list_deployments", lambda: [{"deployment_id": DEPLOYMENT_ID}])
    monkeypatch.setattr(serving, "undeploy", lambda d, r=False: removed.append((d, r)) or {"removed": 1})
    client = RunnerDeployer(runner, TOKEN)
    assert client.list_deployments() == [{"deployment_id": DEPLOYMENT_ID}]
    assert client.remove(DEPLOYMENT_ID, remove_image=True) == {"removed": 1}
    assert removed == [(DEPLOYMENT_ID, True)]


def test_the_runner_is_used_only_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_URL", "")
    assert isinstance(get_deployer(), LocalDeployer)
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_TOKEN", "")
    with pytest.raises(DeploymentError, match="DEPLOY_RUNNER_TOKEN"):
        get_deployer()
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_TOKEN", TOKEN)
    deployer = get_deployer()
    assert isinstance(deployer, RunnerDeployer)
    with pytest.raises(DeploymentError, match="not reachable"):
        deployer.list_deployments()
    assert deployer_module.DEPLOY_TIMEOUT >= 600


def test_kubernetes_scaling_goes_through_the_runner(runner: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.deployment import kubernetes

    calls: list[tuple[str, str, int, str, bool]] = []

    def fake_scale(deployment_id: str, namespace: str, replicas: int, context: str = "", wait: bool = False) -> dict[str, Any]:
        calls.append((deployment_id, namespace, replicas, context, wait))
        return {"deployment_id": deployment_id, "replicas": replicas, "kubectl_output": "scaled"}

    monkeypatch.setattr(kubernetes, "scale", fake_scale)
    client = RunnerDeployer(runner, TOKEN)
    assert client.kubernetes_scale(DEPLOYMENT_ID, "ml", 0)["replicas"] == 0
    assert client.kubernetes_scale(DEPLOYMENT_ID, "ml", 2, "kind", wait=True)["replicas"] == 2
    assert calls == [(DEPLOYMENT_ID, "ml", 0, "", False), (DEPLOYMENT_ID, "ml", 2, "kind", True)]
    with pytest.raises(DeploymentError, match="422"):
        client.kubernetes_scale("not-an-id", "ml", 1)
