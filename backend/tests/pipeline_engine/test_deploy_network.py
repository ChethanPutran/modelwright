"""ISS-0049: a deployer inside a container (the Compose deploy runner) health-checks model servers on a shared network."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import docker.errors
import pytest

from backend.core.engines.ml.serving import deploy as serving


class _Container:
    def __init__(self, name: str, ports: dict[str, Any]) -> None:
        self.name, self.id, self.status = name, f"{name}-id-0000", "running"
        self.attrs: dict[str, Any] = {"NetworkSettings": {"Ports": ports}, "RestartCount": 0}

    def reload(self) -> None:
        return None


class _Containers:
    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    def get(self, name: str) -> Any:
        raise docker.errors.NotFound(name)

    def run(self, tag: str, **kwargs: Any) -> _Container:
        self.runs.append(kwargs)
        assigned = [{"HostIp": "127.0.0.1", "HostPort": str(49153 + len(self.runs))}]
        return _Container(kwargs["name"], {f"{serving.CONTAINER_PORT}/tcp": assigned})


class _Response(io.BytesIO):
    status = 200

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> tuple[_Containers, list[str]]:
    containers = _Containers()
    probed: list[str] = []

    class _Client:
        def __init__(self) -> None:
            self.containers = containers

    client = _Client()
    image = type("Image", (), {"id": "sha256:abc", "attrs": {"Size": 1_000_000}})()
    monkeypatch.setattr(serving, "_client", lambda: client)
    monkeypatch.setattr(serving, "build_image", lambda *a, **k: ("modelwright/model-x:latest", image, Path("/ctx")))

    def urlopen(request: Any, timeout: float = 0) -> _Response:
        url = request if isinstance(request, str) else request.full_url
        probed.append(url)
        return _Response(json.dumps({"model": "tiny"}).encode())

    monkeypatch.setattr(serving.urllib.request, "urlopen", urlopen)
    return containers, probed


def test_on_a_network_docker_picks_the_port_and_the_server_is_probed_by_name(
    fake_docker: tuple[_Containers, list[str]], tmp_path: Path
) -> None:
    containers, probed = fake_docker
    result = serving.deploy_model("/m", "11111111-2222-3333-4444-555555555555", tmp_path, replicas=2, network="models")
    assert [r["network"] for r in containers.runs] == ["models", "models"]
    assert [r["ports"][f"{serving.CONTAINER_PORT}/tcp"] for r in containers.runs] == [("127.0.0.1", None)] * 2
    names = [r["name"] for r in containers.runs]
    assert {f"http://{n}:{serving.CONTAINER_PORT}/health" for n in names} <= set(probed)
    assert not any("localhost" in url for url in probed)
    assert result["endpoints"] == ["http://localhost:49154", "http://localhost:49155"]
    assert result["model_info"] == {"model": "tiny"}


def test_on_the_host_the_published_port_is_probed(
    fake_docker: tuple[_Containers, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    containers, probed = fake_docker
    monkeypatch.setattr(serving, "_free_port", lambda preferred=None, host="127.0.0.1": 41000)
    result = serving.deploy_model("/m", "11111111-2222-3333-4444-555555555555", tmp_path, network="")
    assert "network" not in containers.runs[0]
    assert containers.runs[0]["ports"][f"{serving.CONTAINER_PORT}/tcp"] == ("127.0.0.1", 41000)
    assert probed[0] == "http://localhost:41000/health" and result["endpoint"] == "http://localhost:41000"


def test_a_read_only_runtime_folder_does_not_stop_the_settings_import(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from backend.core.platform import config

    def refuse(self: Path, *args: Any, **kwargs: Any) -> None:
        raise OSError(30, "Read-only file system", str(self))

    monkeypatch.setattr(Path, "mkdir", refuse)
    with caplog.at_level(logging.WARNING, logger="backend.core.platform.config"):
        config.ensure_directories()
    assert "Read-only file system" in caplog.text
