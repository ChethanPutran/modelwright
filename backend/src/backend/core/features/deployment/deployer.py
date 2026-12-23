"""Who touches Docker for deployments: this process, or the deploy runner (ISS-0028).

``get_deployer()`` returns the local implementation unless ``DEPLOY_RUNNER_URL`` is set, in which case every call goes
to the runner over HTTP with ``DEPLOY_RUNNER_TOKEN``. Both expose the same operations, including the platform's calls
to the model servers themselves (``call_model``, ``model_http.py``), since in Compose only the runner can reach them.

A rollout candidate of a Kubernetes deployment is started and stopped through the same ``start_candidate`` and
``stop_candidate`` with ``target="kubernetes"`` and the namespace (``kubernetes.py``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol

from backend.core.engines.ml.serving.deploy import DeploymentError
from backend.core.engines.ml.serving.logs import DEFAULT_TAIL, HEARTBEAT_SECONDS, LogLine
from backend.core.features.deployment.model_http import (
    DEFAULT_TIMEOUT_SECONDS,
    KUBERNETES,
    ModelAnswer,
    ModelServerUnreachableError,
    call_direct,
)

logger = logging.getLogger(__name__)

Report = Callable[[float | None, str], None]
DEPLOY_TIMEOUT = 3600  # seconds; the first image build downloads torch
DEPLOYMENTS_KIND = "deployments"


def deployment_root(project_id: str | None) -> Path:
    """Where a project's deployments keep their build contexts, manifests and token files (ISS-0416):
    ``<data>/deployments/<project>``, a project folder that ``tenancy.projects.path_project`` recognises. ValueError
    for a project id that is not one (it names a folder)."""
    from backend.core.platform.config import settings
    from backend.core.tenancy.projects import DEFAULT_PROJECT, PROJECT_FOLDER_RE

    project = project_id or DEFAULT_PROJECT
    if not PROJECT_FOLDER_RE.fullmatch(project):
        raise ValueError(f"{project!r} is not a project id")
    base = os.path.realpath(Path(settings.DATA_STORAGE_PATH) / DEPLOYMENTS_KIND)
    root = os.path.realpath(os.path.join(base, project))
    if not root.startswith(base + os.sep):
        raise ValueError(f"{project!r} is not a project id")
    return Path(root)


def legacy_deployment_root() -> Path:
    """The flat folder of deployments made before project folders; their token files are still read from it."""
    from backend.core.platform.config import settings

    return (Path(settings.DATA_STORAGE_PATH) / DEPLOYMENTS_KIND).resolve()


def _root_project(context_root: Path) -> str:
    """The project of a build-context root (``deployment_root``), sent to the runner, which keeps its own copy of the
    layout and checks the name again."""
    from backend.core.tenancy.projects import DEFAULT_PROJECT

    root = context_root.resolve()
    return root.name if root.parent == legacy_deployment_root() else DEFAULT_PROJECT

START_TIMEOUT_SECONDS = 240  # a started deployment loads its model before it answers /health


class Deployer(Protocol):
    def deploy(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]: ...

    def deploy_kubernetes(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]: ...

    def list_deployments(self) -> list[dict[str, Any]]: ...

    def remove(self, deployment_id: str, remove_image: bool = False) -> dict[str, Any]: ...

    def restart(self, deployment_id: str) -> dict[str, Any]: ...

    def stop(self, deployment_id: str) -> dict[str, Any]: ...

    def start(self, deployment_id: str) -> dict[str, Any]: ...

    def start_candidate(
        self,
        model_path: str,
        deployment_id: str,
        version: int,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]: ...

    def stop_candidate(
        self, deployment_id: str, version: int | None = None, namespace: str = "", kube_context: str = ""
    ) -> dict[str, Any]: ...

    def upgrade(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]: ...

    def kubernetes_pods(self, deployment_id: str, namespace: str, kube_context: str = "") -> list[dict[str, Any]]: ...

    def kubernetes_scale(
        self, deployment_id: str, namespace: str, replicas: int, kube_context: str = "", wait: bool = False
    ) -> dict[str, Any]: ...

    def logs(
        self,
        deployment_id: str,
        kubernetes: dict[str, str] | None = None,
        replica: str | None = None,
        tail: int = DEFAULT_TAIL,
        follow: bool = False,
        stop: threading.Event | None = None,
    ) -> Iterator[LogLine | None]:
        """The model servers' output (D26 §4): Docker containers, or with ``kubernetes`` ({namespace, kube_context})
        the deployment's pods. ``None`` items are heartbeats while following; ``stop`` ends a followed stream."""
        ...

    def call_model(
        self,
        container: dict[str, Any],
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ModelAnswer: ...


class LocalDeployer:
    """This process uses the Docker socket itself (development; SECURITY.md)."""

    def deploy(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        from backend.core.engines.ml.serving.deploy import deploy_model

        return deploy_model(model_path, deployment_id, context_root, report=report, should_stop=should_stop, **options)

    def deploy_kubernetes(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        from backend.core.features.deployment.kubernetes import deploy_kubernetes

        return deploy_kubernetes(
            model_path, deployment_id, context_root, report=report, should_stop=should_stop, **options
        )

    def list_deployments(self) -> list[dict[str, Any]]:
        from backend.core.engines.ml.serving.deploy import list_deployments

        return list_deployments()

    def remove(self, deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
        from backend.core.engines.ml.serving.deploy import undeploy

        return undeploy(deployment_id, remove_image)

    def restart(self, deployment_id: str) -> dict[str, Any]:
        from backend.core.engines.ml.serving.deploy import restart

        return restart(deployment_id)

    def stop(self, deployment_id: str) -> dict[str, Any]:
        from backend.core.engines.ml.serving.deploy import stop_containers

        return stop_containers(deployment_id)

    def start(self, deployment_id: str) -> dict[str, Any]:
        from backend.core.engines.ml.serving.deploy import start_containers

        return start_containers(deployment_id)

    def start_candidate(
        self,
        model_path: str,
        deployment_id: str,
        version: int,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        if options.pop("target", None) == KUBERNETES:
            from backend.core.features.deployment.kubernetes import start_candidate_kubernetes

            return start_candidate_kubernetes(
                model_path, deployment_id, version, context_root, report=report, should_stop=should_stop, **options
            )
        from backend.core.engines.ml.serving.candidates import start_candidate

        return start_candidate(
            model_path, deployment_id, version, context_root, report=report, should_stop=should_stop, **options
        )

    def stop_candidate(
        self, deployment_id: str, version: int | None = None, namespace: str = "", kube_context: str = ""
    ) -> dict[str, Any]:
        if namespace:
            from backend.core.features.deployment.kubernetes import stop_candidate_kubernetes

            if version is None:
                raise DeploymentError("Name the candidate version to remove from the cluster")
            return stop_candidate_kubernetes(deployment_id, version, namespace, kube_context)
        from backend.core.engines.ml.serving.candidates import stop_candidate

        return stop_candidate(deployment_id, version)

    def upgrade(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        from backend.core.engines.ml.serving.deploy import upgrade_replicas

        return upgrade_replicas(
            model_path, deployment_id, context_root, report=report, should_stop=should_stop, **options
        )

    def kubernetes_pods(self, deployment_id: str, namespace: str, kube_context: str = "") -> list[dict[str, Any]]:
        from backend.core.features.deployment.kubernetes import list_pods

        return list_pods(deployment_id, namespace, kube_context)

    def kubernetes_scale(
        self, deployment_id: str, namespace: str, replicas: int, kube_context: str = "", wait: bool = False
    ) -> dict[str, Any]:
        from backend.core.features.deployment.kubernetes import scale

        return scale(deployment_id, namespace, replicas, kube_context, wait)

    def logs(
        self,
        deployment_id: str,
        kubernetes: dict[str, str] | None = None,
        replica: str | None = None,
        tail: int = DEFAULT_TAIL,
        follow: bool = False,
        stop: threading.Event | None = None,
    ) -> Iterator[LogLine | None]:
        if kubernetes is not None:
            from backend.core.features.deployment.kubernetes import pod_logs

            return pod_logs(
                deployment_id, kubernetes.get("namespace") or "default", kubernetes.get("kube_context") or "",
                replica, tail, follow, stop,
            )
        from backend.core.engines.ml.serving.logs import docker_logs

        return docker_logs(deployment_id, replica, tail, follow, stop)

    def call_model(
        self,
        container: dict[str, Any],
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ModelAnswer:
        return call_direct(container, method, path, body, headers, timeout)


class RunnerDeployer:
    """Calls the deploy runner; progress lines arrive as the image builds."""

    def __init__(self, url: str, token: str) -> None:
        if not token:
            raise DeploymentError("DEPLOY_RUNNER_URL is set but DEPLOY_RUNNER_TOKEN is empty")
        if not token.isascii():
            raise DeploymentError(
                "DEPLOY_RUNNER_TOKEN has characters outside ASCII (a placeholder such as '…' was probably left in "
                "place); set the real token and restart"
            )
        self.url = url.rstrip("/")
        self.token = token

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
        )
        try:
            return urllib.request.urlopen(request, timeout=timeout)  # the URL comes from settings, not users
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise DeploymentError(f"Deploy runner refused {method} {path} ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise DeploymentError(f"Deploy runner at {self.url} is not reachable: {exc.reason}") from exc

    def _stream(
        self, path: str, body: dict[str, Any], report: Report, should_stop: Callable[[], bool]
    ) -> dict[str, Any]:
        with self._request("POST", path, body, timeout=DEPLOY_TIMEOUT) as response:
            for raw in response:
                line = json.loads(raw)
                if "progress" in line:
                    report(line["progress"], line["message"])
                elif "result" in line:
                    return dict(line["result"])
                elif "error" in line:
                    raise DeploymentError(line["error"])
                if should_stop():
                    raise DeploymentError("Deployment stopped by the user (the runner finishes the current build)")
        raise DeploymentError("The deploy runner closed the connection without a result")

    def deploy(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        return self._stream(
            "/deploy",
            {"model_path": model_path, "deployment_id": deployment_id, "project_id": _root_project(context_root), **options},
            report,
            should_stop,
        )

    def deploy_kubernetes(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        return self._stream(
            "/kubernetes",
            {"model_path": model_path, "deployment_id": deployment_id, "project_id": _root_project(context_root), **options},
            report,
            should_stop,
        )

    def list_deployments(self) -> list[dict[str, Any]]:
        with self._request("GET", "/deployments") as response:
            return list(json.loads(response.read()))

    def remove(self, deployment_id: str, remove_image: bool = False) -> dict[str, Any]:
        query = "?remove_image=true" if remove_image else ""
        with self._request("DELETE", f"/deployments/{deployment_id}{query}") as response:
            return dict(json.loads(response.read()))

    def restart(self, deployment_id: str) -> dict[str, Any]:
        with self._request("POST", f"/deployments/{deployment_id}/restart") as response:
            return dict(json.loads(response.read()))

    def stop(self, deployment_id: str) -> dict[str, Any]:
        with self._request("POST", f"/deployments/{deployment_id}/stop") as response:
            return dict(json.loads(response.read()))

    def start(self, deployment_id: str) -> dict[str, Any]:
        with self._request("POST", f"/deployments/{deployment_id}/start", timeout=START_TIMEOUT_SECONDS) as response:
            return dict(json.loads(response.read()))

    def start_candidate(
        self,
        model_path: str,
        deployment_id: str,
        version: int,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        body = {
            "model_path": model_path,
            "deployment_id": deployment_id,
            "version": version,
            "project_id": _root_project(context_root),
            **options,
        }
        return self._stream("/candidates", body, report, should_stop)

    def stop_candidate(
        self, deployment_id: str, version: int | None = None, namespace: str = "", kube_context: str = ""
    ) -> dict[str, Any]:
        params = {
            k: v for k, v in (("version", version), ("namespace", namespace), ("kube_context", kube_context)) if v
        }
        query = "?" + urllib.parse.urlencode(params) if params else ""
        with self._request("DELETE", f"/deployments/{deployment_id}/candidates{query}") as response:
            return dict(json.loads(response.read()))

    def upgrade(
        self,
        model_path: str,
        deployment_id: str,
        context_root: Path,
        report: Report,
        should_stop: Callable[[], bool],
        **options: Any,
    ) -> dict[str, Any]:
        body = {
            "model_path": model_path,
            "deployment_id": deployment_id,
            "project_id": _root_project(context_root),
            **options,
        }
        return self._stream(f"/deployments/{deployment_id}/upgrade", body, report, should_stop)

    def kubernetes_pods(self, deployment_id: str, namespace: str, kube_context: str = "") -> list[dict[str, Any]]:
        query = urllib.parse.urlencode({"namespace": namespace, "kube_context": kube_context})
        with self._request("GET", f"/deployments/{deployment_id}/pods?{query}") as response:
            return list(json.loads(response.read()))

    def kubernetes_scale(
        self, deployment_id: str, namespace: str, replicas: int, kube_context: str = "", wait: bool = False
    ) -> dict[str, Any]:
        body = {"namespace": namespace, "kube_context": kube_context, "replicas": replicas, "wait": wait}
        with self._request(
            "POST", f"/deployments/{deployment_id}/scale", body, timeout=START_TIMEOUT_SECONDS + 30
        ) as response:
            return dict(json.loads(response.read()))

    def logs(
        self,
        deployment_id: str,
        kubernetes: dict[str, str] | None = None,
        replica: str | None = None,
        tail: int = DEFAULT_TAIL,
        follow: bool = False,
        stop: threading.Event | None = None,
    ) -> Iterator[LogLine | None]:
        """The runner's ``GET /deployments/{id}/logs``: JSON lines, ``{}`` for a heartbeat."""
        params: dict[str, Any] = {"tail": tail, "follow": "true" if follow else "false"}
        if replica:
            params["replica"] = replica
        if kubernetes is not None:
            params.update(target="kubernetes", **{k: v for k, v in kubernetes.items() if v})
        path = f"/deployments/{urllib.parse.quote(deployment_id)}/logs?{urllib.parse.urlencode(params)}"
        # The runner sends a heartbeat at least every HEARTBEAT_SECONDS, so a longer read timeout means it is gone.
        response = self._request("GET", path, timeout=HEARTBEAT_SECONDS * 4)
        try:
            for raw in response:
                entry = json.loads(raw)
                yield entry or None
                if stop is not None and stop.is_set():
                    return
        finally:
            response.close()

    def call_model(
        self,
        container: dict[str, Any],
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ModelAnswer:
        """The runner makes the call: it looks the container up among its own and reaches it on its network."""
        request = {
            "container": container.get("container"),
            "namespace": container.get("namespace") or "",
            "kube_context": container.get("kube_context") or "",
            "method": method,
            "path": path,
            "headers": headers or {},
            "body": body.decode("utf-8") if body is not None else None,
            "timeout": timeout,
        }
        try:
            with self._request(
                "POST", f"/deployments/{container.get('deployment_id')}/call", request, timeout=timeout + 5
            ) as response:
                return ModelAnswer.from_dict(json.loads(response.read()))
        except (DeploymentError, ValueError, KeyError) as exc:
            raise ModelServerUnreachableError(str(exc)) from exc


def get_deployer() -> Deployer:
    from backend.core.platform.config import settings

    if settings.DEPLOY_RUNNER_URL:
        return RunnerDeployer(settings.DEPLOY_RUNNER_URL, settings.DEPLOY_RUNNER_TOKEN)
    return LocalDeployer()
