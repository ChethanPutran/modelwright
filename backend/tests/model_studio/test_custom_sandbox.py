"""Isolation tier T1 of custom component tests (ISS-0122): hardened container options, timeout, cleanup, tier rules.

Docker is faked. The live container tests run only with MW_LIVE_SANDBOX_IMAGE set to a local image with Python and
PyTorch (e.g. ``llm-platform-backend:cpu``); they never pull an image.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import docker
import pytest
import requests
import uvicorn

from backend.core.engines.model_studio import custom_components as custom
from backend.core.engines.model_studio import custom_sandbox as sandbox
from backend.core.engines.model_studio.config import MODEL_STUDIO
from backend.core.engines.model_studio.custom_sandbox import CustomCodeSandboxError, CustomTestRequest
from backend.core.features.deployment.runner import app
from backend.core.platform.config import settings

IMAGE = "mw-test/torch:1"
TOKEN = "test-runner-token-0123456789"
LIVE_IMAGE = os.environ.get("MW_LIVE_SANDBOX_IMAGE", "")
REPLY = {"ok": True, "output_shapes": {"y": [2, 4]}, "parameters": 12, "error": None}


def _request(**changes: Any) -> CustomTestRequest:
    fields: dict[str, Any] = {
        "source": "import torch\nfrom torch import nn\n\n\nclass Twice(nn.Module):\n"
        "    def forward(self, x):\n        return x * 2\n",
        "class_name": "Twice",
        "params": {},
        "input_shapes": {"x": [2, 4]},
        "output_ports": ["y"],
        "cpu_seconds": 30,
        "memory_bytes": 2048 * 1024 * 1024,
    }
    return CustomTestRequest(**{**fields, **changes})


class FakeContainer:
    def __init__(self, options: dict[str, Any], stdout: bytes, stderr: bytes, hang: bool, oom: bool) -> None:
        self.options = options
        self.name = options["name"]
        self.events: list[Any] = []
        self.stdout, self.stderr, self.hang = stdout, stderr, hang
        self.attrs = {"State": {"OOMKilled": oom}}

    def start(self) -> None:
        self.events.append("start")

    def wait(self, timeout: int) -> dict[str, int]:
        self.events.append(("wait", timeout))
        if self.hang:
            raise requests.exceptions.ReadTimeout("read timed out")
        return {"StatusCode": 137 if self.attrs["State"]["OOMKilled"] else 0}

    def kill(self) -> None:
        self.events.append("kill")

    def reload(self) -> None:
        self.events.append("reload")

    def logs(self, stdout: bool = True, stderr: bool = False, tail: Any = "all") -> bytes:
        return self.stdout if stdout else self.stderr

    def remove(self, force: bool = False) -> None:
        self.events.append(("remove", force))


class FakeDocker:
    def __init__(
        self,
        images: tuple[str, ...] = (IMAGE,),
        stdout: bytes = b"",
        stderr: bytes = b"",
        hang: bool = False,
        oom: bool = False,
    ) -> None:
        self.created: list[FakeContainer] = []
        outer = self

        class Images:
            def get(self, name: str) -> object:
                if name not in images:
                    raise docker.errors.ImageNotFound(f"No such image: {name}")
                return object()

        class Containers:
            def create(self, **options: Any) -> FakeContainer:
                container = FakeContainer(options, stdout, stderr, hang, oom)
                outer.created.append(container)
                return container

        self.images = Images()
        self.containers = Containers()


def test_the_container_gets_every_hardening_option_and_nothing_from_the_host() -> None:
    request = _request()
    options = sandbox.container_options(request, IMAGE, MODEL_STUDIO)
    assert options["image"] == IMAGE
    assert options["network_mode"] == "none"
    assert options["read_only"] is True
    assert options["user"] == "65534:65534"
    assert options["cap_drop"] == ["ALL"]
    assert options["security_opt"] == ["no-new-privileges:true"]
    assert options["privileged"] is False
    assert options["ipc_mode"] == "none"
    assert options["pids_limit"] == MODEL_STUDIO.custom_container_pids
    memory = f"{MODEL_STUDIO.custom_test_memory_mb}m"
    assert options["mem_limit"] == options["memswap_limit"] == memory  # no swap on top
    assert options["nano_cpus"] == int(MODEL_STUDIO.custom_container_cpus * 1_000_000_000)
    assert options["ulimits"] == [{"name": "core", "soft": 0, "hard": 0}]
    assert options["tmpfs"] == {"/tmp": f"rw,noexec,nosuid,nodev,size={MODEL_STUDIO.custom_container_tmpfs_mb}m"}
    assert options["working_dir"] == "/tmp"
    assert options["labels"] == {sandbox.LABEL: "1"}
    # Nothing of the host: no mounts, devices, published ports, extra networks or socket.
    for key in ("volumes", "mounts", "devices", "ports", "network", "cap_add", "volumes_from", "pid_mode"):
        assert key not in options
    # The runner arrives as the -c argument and the request as the only non-trivial environment variable.
    assert options["entrypoint"] == ["python"]
    assert options["command"][:2] == ["-I", "-c"]
    assert options["command"][2] == sandbox.RUNNER.read_text()
    env = options["environment"]
    assert set(env) == {sandbox.REQUEST_ENV, "HOME", "TMPDIR", "OMP_NUM_THREADS"}
    assert CustomTestRequest(**json.loads(env[sandbox.REQUEST_ENV])) == request


def test_a_finished_container_gives_its_reply_and_is_removed() -> None:
    fake = FakeDocker(stdout=b"torch says hi\n" + json.dumps(REPLY).encode() + b"\n")
    assert sandbox.run_locally(_request(), 10, IMAGE, MODEL_STUDIO, client=fake) == REPLY
    container = fake.created[0]
    limit = 10 + MODEL_STUDIO.custom_container_start_seconds
    assert container.events == ["start", ("wait", limit), ("remove", True)]


def test_a_container_past_its_time_is_killed_then_removed() -> None:
    fake = FakeDocker(hang=True)
    reply = sandbox.run_locally(_request(), 5, IMAGE, MODEL_STUDIO, client=fake)
    assert reply["ok"] is False and "longer than" in reply["error"]
    assert fake.created[0].events[-2:] == ["kill", ("remove", True)]


def test_a_container_killed_at_its_memory_limit_says_so_and_is_removed() -> None:
    fake = FakeDocker(oom=True)
    reply = sandbox.run_locally(_request(), 5, IMAGE, MODEL_STUDIO, client=fake)
    assert reply["ok"] is False and "memory limit" in reply["error"]
    assert fake.created[0].events[-1] == ("remove", True)


def test_a_container_that_ends_without_a_reply_reports_its_last_error_line() -> None:
    fake = FakeDocker(stderr=b"Traceback ...\nImportError: no torch\n")
    reply = sandbox.run_locally(_request(), 5, IMAGE, MODEL_STUDIO, client=fake)
    assert reply["ok"] is False and "ImportError: no torch" in reply["error"]


def test_a_missing_or_unset_image_is_a_clear_error_and_never_pulled() -> None:
    fake = FakeDocker(images=())
    with pytest.raises(CustomCodeSandboxError, match="not on this Docker host"):
        sandbox.run_locally(_request(), 5, IMAGE, MODEL_STUDIO, client=fake)
    with pytest.raises(CustomCodeSandboxError, match="CUSTOM_CODE_IMAGE is empty"):
        sandbox.run_locally(_request(), 5, "", MODEL_STUDIO, client=fake)
    assert fake.created == []


def test_unreachable_docker_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_daemon() -> None:
        raise docker.errors.DockerException("Error while fetching server API version")

    monkeypatch.setattr(docker, "from_env", no_daemon)
    with pytest.raises(CustomCodeSandboxError, match="Docker is not reachable"):
        sandbox.run_locally(_request(), 5, IMAGE, MODEL_STUDIO)


@pytest.mark.parametrize(
    ("mode", "isolation", "auth_on", "allowed"),
    [
        ("auto", "process", False, True),
        ("auto", "container", False, True),
        ("auto", "process", True, False),
        ("auto", "container", True, True),
        ("on", "process", True, False),  # with auth on, only the container tier runs user code
        ("on", "container", True, True),
        ("on", "process", False, True),
        ("off", "container", False, False),
        ("off", "container", True, False),
    ],
)
def test_the_tier_rules(mode: str, isolation: str, auth_on: bool, allowed: bool) -> None:
    if allowed:
        custom.check_execution(mode, isolation, auth_on)
    else:
        with pytest.raises(custom.CustomCodeDisabledError):
            custom.check_execution(mode, isolation, auth_on)


def test_the_container_tier_uses_the_runner_when_configured_else_the_local_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []

    def via_runner(url: str, token: str, request: CustomTestRequest, timeout_seconds: int) -> dict[str, Any]:
        calls.append(("runner", url))
        return REPLY

    def locally(request: CustomTestRequest, timeout_seconds: int, image: str, config: Any) -> dict[str, Any]:
        calls.append(("local", image))
        return REPLY

    monkeypatch.setattr(sandbox, "run_via_runner", via_runner)
    monkeypatch.setattr(sandbox, "run_locally", locally)
    monkeypatch.setattr(settings, "CUSTOM_CODE_IMAGE", IMAGE)
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_URL", "")
    sandbox.run_in_container(_request(), 5)
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_URL", "http://runner:8100")
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_TOKEN", TOKEN)
    sandbox.run_in_container(_request(), 5)
    assert calls == [("local", IMAGE), ("runner", "http://runner:8100")]


def test_run_test_at_the_container_tier_never_starts_a_child_process(monkeypatch: pytest.MonkeyPatch) -> None:
    record = {
        "name": "Twice",
        "source_hash": "sha256:x",
        "params": [],
        "ports": [
            {"direction": "in", "name": "x", "shape": "[B, D]"},
            {"direction": "out", "name": "y", "shape": "[B, D]"},
        ],
        "init_source": "",
        "forward_source": "def forward(self, x):\n    return x * 2",
        "shape_rule": "out = x",
    }
    monkeypatch.setattr(custom, "_run_child", lambda *a: pytest.fail("T0 used at the container tier"))
    monkeypatch.setattr(custom, "run_in_container", lambda req, t, config: {**REPLY, "output_shapes": {"y": [2, 4]}})
    result = custom.run_test(record, {"x": [2, 4]}, None, MODEL_STUDIO, custom.CONTAINER)
    assert result["ok"] and result["matches_rule"]


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr(settings, "DEPLOY_RUNNER_TOKEN", TOKEN)
    monkeypatch.setattr(settings, "CUSTOM_CODE_IMAGE", IMAGE)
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


def test_the_deploy_runner_runs_the_test_with_its_own_image(runner: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_local(request: CustomTestRequest, timeout_seconds: int, image: str) -> dict[str, Any]:
        seen.update(request=request, timeout=timeout_seconds, image=image)
        return REPLY

    monkeypatch.setattr(sandbox, "run_locally", fake_local)
    assert sandbox.run_via_runner(runner, TOKEN, _request(), 7) == REPLY
    assert seen == {"request": _request(), "timeout": 7, "image": IMAGE}

    def no_docker(request: CustomTestRequest, timeout_seconds: int, image: str) -> dict[str, Any]:
        raise CustomCodeSandboxError("Docker is not reachable here")

    monkeypatch.setattr(sandbox, "run_locally", no_docker)
    with pytest.raises(CustomCodeSandboxError, match=r"refused the test \(503\).*Docker is not reachable here"):
        sandbox.run_via_runner(runner, TOKEN, _request(), 7)
    with pytest.raises(CustomCodeSandboxError, match=r"\(401\)"):
        sandbox.run_via_runner(runner, "wrong-token", _request(), 7)
    with pytest.raises(CustomCodeSandboxError, match="TOKEN is empty"):
        sandbox.run_via_runner(runner, "", _request(), 7)


# ---- live (opt-in): a real hardened container --------------------------------------------------------------------

live = pytest.mark.skipif(not LIVE_IMAGE, reason="set MW_LIVE_SANDBOX_IMAGE to a local image with torch")


def _live(forward: str) -> dict[str, Any]:
    source = f"import torch\nfrom torch import nn\n\n\nclass Probe(nn.Module):\n{forward}"
    return sandbox.run_locally(_request(source=source, class_name="Probe"), 60, LIVE_IMAGE)


@live
def test_live_a_component_runs_in_the_hardened_container() -> None:
    reply = _live("    def forward(self, x):\n        return x * 2\n")
    assert reply == {"ok": True, "output_shapes": {"y": [2, 4]}, "parameters": 0, "error": None}
    assert docker.from_env().containers.list(all=True, filters={"label": sandbox.LABEL}) == []


@live
def test_live_the_container_has_no_network_no_writable_root_and_no_root_user() -> None:
    probe = (
        "    def forward(self, x):\n"
        "        import os, socket\n"
        "        assert os.getuid() == 65534, os.getuid()\n"
        "        try:\n"
        "            open('/probe', 'w')\n"
        "            raise AssertionError('root filesystem is writable')\n"
        "        except OSError:\n"
        "            pass\n"
        "        try:\n"
        "            socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "            raise AssertionError('network is reachable')\n"
        "        except OSError:\n"
        "            pass\n"
        "        open('/tmp/scratch', 'w').write('ok')\n"
        "        return x\n"
    )
    reply = _live(probe)
    assert reply["ok"], reply
