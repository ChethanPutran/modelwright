"""GPU serving (D26 §5.5, ISS-0548): the CUDA image, the device request, the runtime check and the Kubernetes limit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.serving import deploy
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.deploy import DeploymentError
from backend.core.features.deployment import kubernetes as k8s

DEPLOYMENT = "0f9e8d7c-6b5a-4321-9876-543210fedcba"


def _language_model(tmp_path: Path) -> str:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    return str(model)


def test_the_cpu_image_is_unchanged_and_the_gpu_image_uses_the_default_wheels(tmp_path: Path) -> None:
    model = _language_model(tmp_path)
    cpu = (deploy.build_context(model, tmp_path / "cpu") / "Dockerfile").read_text()
    gpu = (deploy.build_context(model, tmp_path / "gpu", gpu=True) / "Dockerfile").read_text()
    assert "pip install torch==" in cpu and "--index-url https://download.pytorch.org/whl/cpu" in cpu
    assert "pip install torch==" in gpu and "download.pytorch.org" not in gpu  # the wheels that carry CUDA


def test_gpu_serving_is_refused_for_scikit_learn_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime

    model = tmp_path / "estimator"
    model.mkdir()
    monkeypatch.setattr(graph_runtime, "is_graph_model", lambda path: True)
    monkeypatch.setattr(estimator_runtime, "is_estimator_model", lambda path: True)
    with pytest.raises(DeploymentError, match="scikit-learn model serves on the CPU"):
        deploy.build_context(str(model), tmp_path / "ctx", gpu=True)


def test_the_text_server_moves_the_model_and_the_inputs_to_the_device() -> None:
    from backend.core.engines.ml.serving.server_text import SERVER_PY

    assert 'DEVICE = os.environ.get("DEVICE", "cpu")' in SERVER_PY and "model.to(DEVICE)" in SERVER_PY
    assert SERVER_PY.count(".to(DEVICE)") == 3  # the model and the two request encoders
    assert '"quantized_state_dict" else "cpu"' in SERVER_PY  # int8 models only run on the CPU
    compile(SERVER_PY, "server.py", "exec")


def test_the_graph_and_vision_language_servers_run_on_the_device() -> None:
    from backend.core.engines.ml.serving.server_graph import GRAPH_DOCKERFILE, GRAPH_SERVER_PY
    from backend.core.engines.ml.serving.server_vlm import VLM_DOCKERFILE, VLM_SERVER_PY

    assert '.to(os.environ.get("DEVICE", "cpu"))' in GRAPH_SERVER_PY
    assert 'device=os.environ.get("DEVICE", "cpu")' in VLM_SERVER_PY
    for dockerfile in (GRAPH_DOCKERFILE, VLM_DOCKERFILE):  # the CUDA wheels in a GPU image (D26 §5.5)
        assert "{torch_index}" in dockerfile and "download.pytorch.org" not in dockerfile


def test_a_daemon_without_the_nvidia_runtime_is_refused_clearly() -> None:
    class Daemon:
        def __init__(self, runtimes: dict[str, Any]) -> None:
            self.runtimes = runtimes

        def info(self) -> dict[str, Any]:
            return {"Runtimes": self.runtimes}

    deploy.check_gpu_runtime(Daemon({"runc": {}, "nvidia": {}}))
    with pytest.raises(DeploymentError, match="NVIDIA Container Toolkit"):
        deploy.check_gpu_runtime(Daemon({"runc": {}}))


def test_the_device_request_names_the_pinned_gpus_or_a_count() -> None:
    pinned = deploy.gpu_request(1, "0,2")
    assert pinned["DeviceIDs"] == ["0", "2"] and pinned["Capabilities"] == [["gpu"]]
    counted = deploy.gpu_request(2, "")
    assert counted["Count"] == 2 and not counted["DeviceIDs"]


def test_kubernetes_asks_for_the_gpus_as_a_resource_limit() -> None:
    def limits(gpu: int) -> dict[str, str]:
        docs = k8s.render_manifests(DEPLOYMENT, "img:1", gpu=gpu)
        container = next(d for d in docs if d["kind"] == "Deployment")["spec"]["template"]["spec"]["containers"][0]
        return container["resources"]["limits"]

    assert limits(2)["nvidia.com/gpu"] == "2"
    assert "nvidia.com/gpu" not in limits(0)


def test_the_gpu_settings_are_checked() -> None:
    assert DeploymentConfig(gpu=True, gpu_count=2, gpu_device_ids="0,1").gpu_device_ids == "0,1"
    for bad in ({"gpu_count": 0}, {"gpu_count": 9}, {"gpu_device_ids": "0;rm"}, {"gpu_device_ids": "a"}):
        with pytest.raises(ValueError):
            DeploymentConfig(**bad)


def test_deploy_model_asks_docker_for_the_devices_and_sets_the_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[dict[str, Any]] = []

    class Container:
        id = "abc123abc123abc123"
        name = "llm-model-x-0"
        status = "running"
        attrs: dict[str, Any] = {}

        def reload(self) -> None: ...

    class Containers:
        def get(self, name: str) -> Any:
            import docker.errors

            raise docker.errors.NotFound(name)

        def run(self, tag: str, **kwargs: Any) -> Container:
            runs.append(kwargs)
            return Container()

    class Client:
        containers = Containers()

        def info(self) -> dict[str, Any]:
            return {"Runtimes": {"nvidia": {}}}

    class Image:
        id = "sha"
        attrs: dict[str, Any] = {}

    built: dict[str, Any] = {}

    def fake_build(*args: Any, **kwargs: Any) -> tuple[str, Image, Path]:
        built.update(kwargs)
        return "img:latest", Image(), tmp_path

    monkeypatch.setattr(deploy, "_client", lambda: Client())
    monkeypatch.setattr(deploy, "build_image", fake_build)
    monkeypatch.setattr(deploy, "_free_port", lambda wanted, host: 8123)
    monkeypatch.setattr(deploy, "wait_healthy", lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("no server")))
    deploy.deploy_model("m", DEPLOYMENT, tmp_path, network="", gpu=True, gpu_count=2)
    assert built["gpu"] is True
    assert runs[0]["environment"]["DEVICE"] == "cuda"
    assert runs[0]["device_requests"][0]["Count"] == 2

    runs.clear()
    deploy.deploy_model("m", DEPLOYMENT, tmp_path, network="")
    assert "device_requests" not in runs[0] and "DEVICE" not in runs[0]["environment"]


def test_a_gpu_deployment_without_the_runtime_stops_before_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Client:
        def info(self) -> dict[str, Any]:
            return {"Runtimes": {"runc": {}}}

    monkeypatch.setattr(deploy, "_client", lambda: Client())
    monkeypatch.setattr(deploy, "build_image", lambda *a, **k: pytest.fail("built an image without a GPU runtime"))
    with pytest.raises(DeploymentError, match="NVIDIA"):
        deploy.deploy_model("m", DEPLOYMENT, tmp_path, network="", gpu=True)
