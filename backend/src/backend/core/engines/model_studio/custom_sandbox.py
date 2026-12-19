"""Isolation tier T1 for custom component tests: a hardened, throw-away Docker container (ISS-0122, d17 §4.4).

The container gets nothing from the host: no network, no mounts, no Docker socket, a read-only root filesystem, a
non-root user, no capabilities, ``no-new-privileges``, pids, memory and CPU limits, no core dumps and a small tmpfs
as its only writable folder. The runner (``custom_runner.py``) arrives as the ``python -I -c`` argument and the
request (the component's code and the test inputs) in one environment variable, both read-only to the container.
That is stricter than a read-only bind mount and works the same whether this process or a deploy runner inside
Compose talks to Docker (a bind mount names a path on the Docker host, which a containerised runner does not share).
After the hard timeout the container is killed; it is always removed.

With ``DEPLOY_RUNNER_URL`` set the deploy runner starts the container (``POST /custom-tests``), so the API needs no
Docker socket; otherwise this process uses the local socket. The image is never pulled automatically.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.core.engines.model_studio.config import MODEL_STUDIO, ModelStudioConfig

logger = logging.getLogger(__name__)

RUNNER = Path(__file__).with_name("custom_runner.py")
REQUEST_ENV = "MW_CUSTOM_TEST_REQUEST"  # read by custom_runner.main
LABEL = "modelwright.custom-test"
SANDBOX_USER = "65534:65534"  # nobody:nogroup; exists as a number in every image
SCRATCH = "/tmp"
RUNNER_PATH = "/custom-tests"
HTTP_MARGIN_SECONDS = 30  # on top of the runner's own limit, so the runner answers before this side gives up
NANO = 1_000_000_000
MAX_TEST_SECONDS = 600


class CustomCodeSandboxError(RuntimeError):
    """The container tier cannot run the test (no Docker, no image, runner unreachable); the message says what to do."""


class CustomTestRequest(BaseModel):
    """One test, as the runner script reads it."""

    source: str
    class_name: str
    params: dict[str, Any]  # the component's typed parameters, checked by its validator
    input_shapes: dict[str, list[int]]
    output_ports: list[str]
    input_dtypes: dict[str, str] = Field(default_factory=dict)  # torch dtype names; missing = float32 random values
    cpu_seconds: int = Field(ge=1)
    memory_bytes: int = Field(ge=1)


class ContainerTestRequest(BaseModel):
    """Body of the deploy runner's ``POST /custom-tests``."""

    test: CustomTestRequest
    timeout_seconds: int = Field(ge=1, le=MAX_TEST_SECONDS)


def parse_reply(stdout: str, ended: str) -> dict[str, Any]:
    """The runner's last stdout line; ``ended`` says how the process or container ended when there is none."""
    lines = stdout.strip().splitlines()
    if not lines:
        logger.warning("Custom component test ended without a result: %s", ended)
        return {"ok": False, "error": f"The test process stopped without a result ({ended}); it may have hit a limit"}
    try:
        reply: dict[str, Any] = json.loads(lines[-1])
    except json.JSONDecodeError:
        return {"ok": False, "error": "The test process printed something that is not its result"}
    return reply


def container_options(
    request: CustomTestRequest, image: str, config: ModelStudioConfig = MODEL_STUDIO
) -> dict[str, Any]:
    """Keyword arguments of ``client.containers.create``: every hardening option of tier T1 (d17 §4.2)."""
    memory = f"{config.custom_test_memory_mb}m"
    return {
        "image": image,
        "name": f"mw-custom-test-{uuid.uuid4().hex[:12]}",
        "entrypoint": ["python"],
        "command": ["-I", "-c", RUNNER.read_text()],
        "environment": {
            REQUEST_ENV: request.model_dump_json(),
            "HOME": SCRATCH,
            "TMPDIR": SCRATCH,
            "OMP_NUM_THREADS": "1",
        },
        "working_dir": SCRATCH,
        "user": SANDBOX_USER,
        "network_mode": "none",
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "privileged": False,
        "ipc_mode": "none",
        "pids_limit": config.custom_container_pids,
        "mem_limit": memory,
        "memswap_limit": memory,  # equal to mem_limit: no swap
        "nano_cpus": int(config.custom_container_cpus * NANO),
        "ulimits": [{"name": "core", "soft": 0, "hard": 0}],
        "tmpfs": {SCRATCH: f"rw,noexec,nosuid,nodev,size={config.custom_container_tmpfs_mb}m"},
        "labels": {LABEL: "1"},
    }


def _client() -> Any:
    """A connected Docker client (docker SDK objects are untyped)."""
    try:
        import docker

        client = docker.from_env()
        client.ping()
        return client
    except Exception as exc:  # docker.from_env raises DockerException, requests errors or OSError by setup
        raise CustomCodeSandboxError(
            f"Docker is not reachable ({exc}). CUSTOM_CODE_ISOLATION=container needs Docker: start it and let this "
            "user use it, or set DEPLOY_RUNNER_URL to a deploy runner that has it."
        ) from exc


def _remove(container: Any) -> None:
    import docker

    try:
        container.remove(force=True)
    except docker.errors.DockerException as exc:  # leave a log line; the label lets an operator find it
        logger.warning("Could not remove custom test container %s: %s", container.name, exc)


def run_locally(
    request: CustomTestRequest,
    timeout_seconds: int,
    image: str,
    config: ModelStudioConfig = MODEL_STUDIO,
    client: Any = None,
) -> dict[str, Any]:
    """Run the test in a hardened container on the Docker daemon this process reaches; kill it at the timeout."""
    import docker
    import requests

    if not image:
        raise CustomCodeSandboxError(
            "CUSTOM_CODE_IMAGE is empty: name a local image with Python and PyTorch, e.g. the backend image"
        )
    client = client or _client()
    try:
        client.images.get(image)
    except docker.errors.ImageNotFound as exc:
        raise CustomCodeSandboxError(
            f"The image '{image}' (CUSTOM_CODE_IMAGE) is not on this Docker host; build or pull it first "
            "(it is never pulled automatically)"
        ) from exc
    except docker.errors.DockerException as exc:
        raise CustomCodeSandboxError(f"Docker could not look up the image '{image}': {exc}") from exc
    limit = timeout_seconds + config.custom_container_start_seconds
    try:
        container = client.containers.create(**container_options(request, image, config))
    except docker.errors.DockerException as exc:
        raise CustomCodeSandboxError(f"Docker could not create the test container: {exc}") from exc
    try:
        container.start()
        try:
            status = container.wait(timeout=limit)
        except requests.exceptions.RequestException:  # the wait timed out: the container is still running
            logger.warning("Custom test container %s ran longer than %s s; killing it", container.name, limit)
            try:
                container.kill()
            except docker.errors.DockerException as exc:  # it may have ended in the meantime; remove() follows
                logger.warning("Could not kill custom test container %s: %s", container.name, exc)
            return {"ok": False, "error": f"The test took longer than {limit} s and was stopped"}
        stdout = container.logs(stdout=True, stderr=False).decode(errors="replace")
        code = status.get("StatusCode")
        ended = f"exit code {code}"
        if not stdout.strip():
            container.reload()
            if container.attrs.get("State", {}).get("OOMKilled"):
                ended = f"killed at the memory limit of {config.custom_test_memory_mb} MB"
            else:
                tail = container.logs(stdout=False, stderr=True, tail=1).decode(errors="replace").strip()
                ended = tail or ended
        return parse_reply(stdout, ended)
    except docker.errors.DockerException as exc:
        raise CustomCodeSandboxError(f"Docker failed while running the test container: {exc}") from exc
    finally:
        _remove(container)


def run_via_runner(url: str, token: str, request: CustomTestRequest, timeout_seconds: int) -> dict[str, Any]:
    """Ask the deploy runner (the process that owns the Docker socket) to run the test container."""
    if not token:
        raise CustomCodeSandboxError("DEPLOY_RUNNER_URL is set but DEPLOY_RUNNER_TOKEN is empty")
    body = ContainerTestRequest(test=request, timeout_seconds=timeout_seconds).model_dump_json().encode()
    http_request = urllib.request.Request(
        url.rstrip("/") + RUNNER_PATH,
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    wait = timeout_seconds + MODEL_STUDIO.custom_container_start_seconds + HTTP_MARGIN_SECONDS
    try:
        with urllib.request.urlopen(http_request, timeout=wait) as response:  # the URL comes from settings
            return dict(json.loads(response.read()))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise CustomCodeSandboxError(f"The deploy runner refused the test ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise CustomCodeSandboxError(f"The deploy runner at {url} is not reachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise CustomCodeSandboxError(f"The deploy runner did not answer within {wait} s") from exc


def run_in_container(
    request: CustomTestRequest, timeout_seconds: int, config: ModelStudioConfig = MODEL_STUDIO
) -> dict[str, Any]:
    """Tier T1: through the deploy runner when ``DEPLOY_RUNNER_URL`` is set, else on the local Docker socket."""
    from backend.core.platform.config import settings

    if settings.DEPLOY_RUNNER_URL:
        return run_via_runner(settings.DEPLOY_RUNNER_URL, settings.DEPLOY_RUNNER_TOKEN, request, timeout_seconds)
    return run_locally(request, timeout_seconds, settings.CUSTOM_CODE_IMAGE, config)
