"""HTTP calls from the platform to one model server container or Kubernetes pod (ISS-0165).

The platform calls its model servers for ``/metrics`` (the collector), ``/_routing`` (the rollout split), ``/health``
(the Deployments screen) and the prediction routes ('Try it'). Where the server can be reached from depends on the
setup, so every such call goes through the deployer (``deployer.Deployer.call_model``):

- the local deployer calls ``container_url(container)`` directly: the container by name on ``DEPLOY_NETWORK`` when the
  deployer runs in a container, its published port otherwise, a pod's IP for Kubernetes;
- with ``DEPLOY_RUNNER_URL`` set the deploy runner makes the call (``runner.py`` ``POST /deployments/{id}/call``). In
  Compose the model containers sit on the runner-only ``models`` network and publish on the host's loopback, so only
  the runner can reach them. The runner looks the container up itself among the ones it labelled, so it cannot be
  pointed at another address.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from backend.core.engines.ml.serving.deploy import CONTAINER_PORT

# Routes of a model server the platform may call (core/engines/ml: serving/metrics.py, runtime/served_text.py, runtime/served_graph.py).
MODEL_SERVER_PATHS = ("/metrics", "/_routing", "/_policy", "/_inputs", "/health", "/info", "/predict", "/generate", "/fill-mask",
                      "/v1/completions", "/v1/chat/completions")
MODEL_SERVER_METHODS = ("GET", "PUT", "POST")
# Headers passed on to a model server; anything else (cookies, platform credentials) is dropped.
FORWARDED_HEADERS = ("content-type", "x-api-key", "x-routing-token")
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_TIMEOUT_SECONDS = 120.0
KUBERNETES = "kubernetes"


class ModelServerUnreachableError(OSError):
    """The model server could not be reached (down, no address, or the deploy runner refused)."""


@dataclass
class ModelAnswer:
    """A model server's answer, whatever its status code."""

    status_code: int
    body: bytes
    content_type: str | None
    elapsed_ms: float

    def json(self) -> Any:
        return json.loads(self.body)

    def as_dict(self) -> dict[str, Any]:
        """For the runner's JSON answer."""
        return {
            "status_code": self.status_code,
            "body": self.body.decode("utf-8", errors="replace"),
            "content_type": self.content_type,
            "elapsed_ms": self.elapsed_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelAnswer:
        return cls(
            status_code=int(data["status_code"]),
            body=str(data.get("body") or "").encode("utf-8"),
            content_type=data.get("content_type"),
            elapsed_ms=float(data.get("elapsed_ms") or 0.0),
        )


def container_url(container: dict[str, Any]) -> str | None:
    """Where this process reaches one model container: a pod's IP (Kubernetes), the container by name on
    ``DEPLOY_NETWORK``, else its published endpoint."""
    from backend.core.platform.config import settings

    if container.get("target") == KUBERNETES:
        endpoint = container.get("endpoint")
        return str(endpoint) if endpoint else None
    if settings.DEPLOY_NETWORK:
        return f"http://{container['container']}:{CONTAINER_PORT}"
    endpoint = container.get("endpoint")
    return str(endpoint) if endpoint else None


def check_call(method: str, path: str) -> None:
    """Refuse a call that is not a model server route (ValueError)."""
    if method not in MODEL_SERVER_METHODS:
        raise ValueError(f"Method {method} is not allowed on a model server")
    if path not in MODEL_SERVER_PATHS:
        raise ValueError(f"{path} is not a model server route ({', '.join(MODEL_SERVER_PATHS)})")


def request_url(
    base_url: str,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> ModelAnswer:
    """One request to ``base_url + path`` (blocking; call it in a thread). An HTTP error status is an answer;
    a server that cannot be reached raises ModelServerUnreachableError."""
    check_call(method, path)
    sent = {k: v for k, v in (headers or {}).items() if k.lower() in FORWARDED_HEADERS}
    request = urllib.request.Request(base_url.rstrip("/") + path, data=body, method=method, headers=sent)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, MAX_TIMEOUT_SECONDS)) as response:
            status, raw, ctype = response.status, response.read(), response.headers.get("content-type")
    except urllib.error.HTTPError as exc:  # the server answered with an error status
        status, raw, ctype = exc.code, exc.read(), exc.headers.get("content-type") if exc.headers else None
    except (OSError, http.client.HTTPException) as exc:  # URLError is an OSError
        raise ModelServerUnreachableError(f"{base_url}{path} did not answer: {exc}") from exc
    return ModelAnswer(status, raw, ctype, round((time.perf_counter() - started) * 1000, 1))


def call_direct(
    container: dict[str, Any],
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> ModelAnswer:
    """Call a container from this process (the local deployer, and the runner on the API's behalf)."""
    url = container_url(container)
    if url is None:
        raise ModelServerUnreachableError(f"{container.get('container')} has no reachable endpoint")
    return request_url(url, method, path, body, headers, timeout)
