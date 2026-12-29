"""The ``docker`` runtime (D23 §7.2): each unit is a container of the worker image with hard limits.

- **Image:** the unit environment's image (``COMPUTE_WORKER_IMAGE`` for ``base``, ``COMPUTE_ENVIRONMENT_IMAGES`` for
  the others; compute/environments.py), built from ``backend/Dockerfile`` (``TORCH_EXTRA=cu`` for GPUs).
- **GPUs:** a device request for the unit's GPUs (needs the NVIDIA container toolkit). Inside, the GPUs are numbered
  from 0, so the worker's ``--gpus`` and ``CUDA_VISIBLE_DEVICES`` are renumbered; the memory fraction still applies.
- **Limits:** ``cpu_cores`` and ``memory_gb`` become the container's CPU and memory limits (hard, unlike ``process``).
- **Files:** with ``ARTIFACT_STORE=local`` the runtime folder is mounted at the same path (steps pass file paths);
  with ``s3`` only the unit's own scratch folder (``RUNTIME_PATH/units/<unit>``) is mounted as the runtime folder.
- **Network:** ``COMPUTE_DOCKER_NETWORK`` (``host`` by default, so the worker reaches Redis as the agent does).
- **Environment:** only the platform's settings and the worker's own variables are passed, not the agent's whole
  environment.
- **Stop:** a graceful stop sends SIGTERM (the worker drains; ``init`` forwards it); a hard stop kills the container.
  Each container is labelled with its node, unit and spec, so a restarted agent adopts the ones still running.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ValidationError

from backend.core.pipeline.compute.agent.launchers.base import (
    EXIT_CODE_UNKNOWN,
    Availability,
    Handle,
    LauncherUnavailableError,
)
from backend.core.pipeline.compute.environments import image_for
from backend.core.pipeline.compute.log_tail import Tail, cut
from backend.core.pipeline.compute.nodes import ComputeUnit

logger = logging.getLogger(__name__)

NODE_LABEL = "modelwright.compute.node"
UNIT_LABEL = "modelwright.compute.unit"
SPEC_LABEL = "modelwright.compute.spec"
CONTAINER_PYTHON = "python"
# Variables the worker needs besides the platform settings (Settings fields).
_PASSED_PREFIXES = ("MW_", "S3_", "AWS_", "HF_", "TRANSFORMERS_", "NVIDIA_")
_PASSED_NAMES = {"PYTHONUNBUFFERED", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"}
_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]")


def container_name(unit_id: str) -> str:
    return "mw-unit-" + _NAME_RE.sub("-", unit_id.replace("/", "--"))


def _setting_names() -> set[str]:
    from backend.core.platform.config import Settings

    return set(Settings.model_fields)


def container_env(env: dict[str, str], unit: ComputeUnit, runtime_path: str) -> dict[str, str]:
    """What the container gets of the worker's environment: the platform settings and the worker's variables, with
    its GPUs renumbered from 0 and the runtime folder as mounted."""
    names = _setting_names()
    passed = {
        key: value
        for key, value in env.items()
        if key in names or key in _PASSED_NAMES or key.startswith(_PASSED_PREFIXES)
    }
    passed["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(len(unit.gpus)))
    passed["RUNTIME_PATH"] = runtime_path
    passed["PYTHONUNBUFFERED"] = "1"
    return passed


def container_command(command: list[str], unit: ComputeUnit) -> list[str]:
    """The worker command inside the container: its Python, and its GPUs as numbered there."""
    inside = [CONTAINER_PYTHON, *command[1:]]
    if "--gpus" in inside:
        at = inside.index("--gpus") + 1
        inside[at] = ",".join(str(i) for i in range(len(unit.gpus))) or "none"
    return inside


class DockerLauncher:
    id: ClassVar[str] = "docker"

    def __init__(self, client: Any = None, runtime_path: Path | None = None) -> None:
        self._client = client
        self._runtime_path = runtime_path

    # -- set-up ------------------------------------------------------------------------------------------------------

    def _docker(self) -> Any:
        if self._client is None:
            try:
                import docker

                self._client = docker.from_env()
            except Exception as exc:  # DockerException, requests errors or OSError by set-up
                raise LauncherUnavailableError(f"Docker is not reachable on this node: {exc}") from exc
        return self._client

    def _runtime(self) -> Path:
        if self._runtime_path is None:
            from backend.core.platform.config import settings

            self._runtime_path = Path(settings.RUNTIME_PATH)
        return self._runtime_path

    def gpus_supported(self) -> bool:
        """Whether Docker can give containers GPUs (the NVIDIA container toolkit registers its runtime)."""
        try:
            info = self._docker().info()
        except LauncherUnavailableError:
            return False
        except Exception as exc:  # noqa: BLE001 - any daemon error means no GPUs through it
            logger.warning("Could not read the Docker daemon's runtimes: %s", exc)
            return False
        return "nvidia" in (info.get("Runtimes") or {})

    def availability(self) -> Availability:
        from backend.core.platform.config import settings

        if not settings.COMPUTE_WORKER_IMAGE:
            return Availability(False, "COMPUTE_WORKER_IMAGE is not set on this node")
        try:
            self._docker().ping()
        except LauncherUnavailableError as exc:
            return Availability(False, str(exc))
        except Exception as exc:  # noqa: BLE001 - any daemon error means it cannot start units
            return Availability(False, f"Docker is not reachable on this node: {exc}")
        return Availability(True)

    # -- units -------------------------------------------------------------------------------------------------------

    def _mounts(self, unit: ComputeUnit) -> tuple[dict[str, dict[str, str]], str]:
        from backend.core.platform.config import settings

        runtime = self._runtime().resolve()
        if settings.ARTIFACT_STORE != "local":
            scratch = runtime / "units" / container_name(unit.id)
            scratch.mkdir(parents=True, exist_ok=True)
            return {str(scratch): {"bind": "/app/var", "mode": "rw"}}, "/app/var"
        return {str(runtime): {"bind": str(runtime), "mode": "rw"}}, str(runtime)

    def start(self, unit: ComputeUnit, command: list[str], env: dict[str, str]) -> Handle:
        from backend.core.platform.config import settings

        image = image_for(unit.environment)
        if not image:
            raise LauncherUnavailableError(f"no image for environment {unit.environment!r} on this node")
        client = self._docker()
        kwargs: dict[str, Any] = {}
        if unit.gpus:
            if not self.gpus_supported():
                raise LauncherUnavailableError("Docker on this node cannot give containers GPUs (NVIDIA toolkit)")
            from docker.types import DeviceRequest

            kwargs["device_requests"] = [DeviceRequest(device_ids=[str(i) for i in unit.gpus], capabilities=[["gpu"]])]
        if unit.cpu_cores:
            kwargs["nano_cpus"] = int(unit.cpu_cores * 1e9)
        if unit.memory_gb:
            kwargs["mem_limit"] = f"{int(unit.memory_gb * 1024)}m"
        volumes, inside_runtime = self._mounts(unit)
        name = container_name(unit.id)
        self._remove(name)  # an exited container of an earlier start
        try:
            container = client.containers.run(
                image,
                container_command(command, unit),
                name=name,
                detach=True,
                init=True,  # forwards SIGTERM to the worker, so a graceful stop drains it
                environment=container_env(env, unit, inside_runtime),
                volumes=volumes,
                network=settings.COMPUTE_DOCKER_NETWORK or None,
                labels={
                    NODE_LABEL: unit.node_id,
                    UNIT_LABEL: unit.id,
                    SPEC_LABEL: json.dumps(unit.model_dump(mode="json")),
                },
                **kwargs,
            )
        except Exception as exc:  # docker raises ImageNotFound, APIError and requests errors
            raise OSError(f"could not start the container of {unit.id}: {exc}") from exc
        container.reload()
        pid = int((container.attrs.get("State") or {}).get("Pid") or 0)
        logger.info("Started unit %s in container %s (image %s)", unit.id, name, image)
        return Handle(unit_id=unit.id, pid=pid, native=container)

    def _remove(self, name: str) -> None:
        try:
            self._docker().containers.get(name).remove(force=True)
        except Exception as exc:  # noqa: BLE001 - NotFound is the usual case
            logger.debug("No container %s to remove: %s", name, exc)

    def _container(self, handle: Handle) -> Any:
        if handle.native is None:
            handle.native = self._docker().containers.get(container_name(handle.unit_id))
        return handle.native

    def stop(self, handle: Handle, graceful: bool) -> None:
        try:
            container = self._container(handle)
            if graceful:
                container.kill(signal="SIGTERM")
            else:
                container.kill()
        except Exception as exc:  # noqa: BLE001 - NotFound or not running: it has already stopped
            logger.debug("Unit %s's container had already stopped: %s", handle.unit_id, exc)

    def status(self, handle: Handle) -> int | None:
        try:
            container = self._container(handle)
            container.reload()
        except Exception:  # noqa: BLE001 - the container is gone
            return EXIT_CODE_UNKNOWN
        state = container.attrs.get("State") or {}
        if state.get("Running"):
            return None
        return int(state.get("ExitCode", EXIT_CODE_UNKNOWN))

    def tail(self, unit_id: str, lines: int) -> Tail:
        """The end of the unit container's output; ``FileNotFoundError`` when there is no such container."""
        try:
            container = self._docker().containers.get(container_name(unit_id))
        except LauncherUnavailableError:
            raise
        except Exception as exc:  # NotFound is the usual case; the SDK is imported lazily
            raise FileNotFoundError(f"no container for {unit_id}: {exc}") from exc
        try:
            data = container.logs(tail=lines)
        except Exception as exc:  # the daemon refused (the container went away meanwhile)
            raise OSError(f"Docker could not give the logs of {unit_id}: {exc}") from exc
        return cut(bytes(data), lines)

    def forget(self, handle: Handle) -> None:
        self._remove(container_name(handle.unit_id))

    def adopt_all(self, node_id: str) -> list[tuple[Handle, ComputeUnit]]:
        adopted: list[tuple[Handle, ComputeUnit]] = []
        try:
            found = self._docker().containers.list(all=True, filters={"label": f"{NODE_LABEL}={node_id}"})
        except LauncherUnavailableError:
            return adopted
        for container in found:
            try:
                unit = ComputeUnit.model_validate(json.loads(container.labels.get(SPEC_LABEL, "")))
            except (ValueError, ValidationError) as exc:
                logger.warning("Ignoring container %s with an unreadable unit: %s", container.name, exc)
                continue
            state = container.attrs.get("State") or {}
            if not state.get("Running"):
                self._remove(container.name)
                continue
            logger.info("Adopted unit %s (container %s) started by an earlier agent", unit.id, container.name)
            handle = Handle(unit_id=unit.id, pid=int(state.get("Pid") or 0), adopted=True, native=container)
            adopted.append((handle, unit))
        return adopted
