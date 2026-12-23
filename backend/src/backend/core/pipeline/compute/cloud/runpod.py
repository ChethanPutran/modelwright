"""RunPod pods (D23 phase 7b): a pod of the worker image runs the join command as its command, so the machine joins
like any registered one without SSH; terminating deletes the pod (its worker's step is queued again by lease
recovery).

- **API:** ``COMPUTE_RUNPOD_API_URL`` (``https://api.runpod.io/v2``; v1 was retired on 2026-11-15) with
  ``COMPUTE_RUNPOD_API_KEY`` as a bearer token: ``POST /pods`` (``name``, ``image``, ``gpu: {id, count}``, ``cloud``,
  ``disk``, ``cmd``, ``dataCenterIds``) → ``id``; ``GET /pods/{id}`` → ``status`` (PROVISIONING, STARTING, RUNNING,
  EXITED, ERROR, TERMINATED); ``DELETE /pods/{id}``.
- **Machine:** ``instance_type`` is the RunPod GPU type (e.g. ``NVIDIA GeForce RTX 4090``), ``region`` an optional
  data center id. The node agent runs with ``--node-id runpod-<pod name>``, the machine id that keys its price.
- **Image:** ``COMPUTE_WORKER_IMAGE`` (``TORCH_EXTRA=cu``), pullable by RunPod; the pod must reach Redis.

Proven against a faked HTTP API only (no RunPod account here); field names follow RunPod's v2 API reference.
"""

from __future__ import annotations

import logging
import secrets
import shlex
import time
from collections.abc import Callable
from typing import Any, ClassVar

import httpx

from backend.core.pipeline.compute.cloud.base import (
    CloudComputeConfigError,
    CloudComputeError,
    CloudComputeTarget,
    CloudMachine,
    JoinCommand,
    ProvisionSpec,
)
from backend.core.pipeline.compute.cloud.lambda_cloud import HTTP_TIMEOUT_SECONDS, http_error
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

START_SECONDS = 15 * 60
POLL_SECONDS = 10.0
_HTTP_NOT_FOUND = 404
_FAILED = {"EXITED", "ERROR", "TERMINATED"}


class RunPodTarget(CloudComputeTarget):
    id: ClassVar[str] = "runpod"
    label: ClassVar[str] = "RunPod pods"
    required_settings: ClassVar[tuple[str, ...]] = ("COMPUTE_RUNPOD_API_KEY", "COMPUTE_WORKER_IMAGE")
    fields: ClassVar[tuple[dict[str, Any], ...]] = (
        {"key": "instance_type", "label": "GPU type", "required": True, "placeholder": "NVIDIA GeForce RTX 4090"},
        {
            "key": "region",
            "label": "Data center",
            "required": False,
            "placeholder": "EU-RO-1",
            "helperText": "Empty: any data center with the GPU.",
        },
    )

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transport = transport  # tests: a fake API
        self._http: httpx.Client | None = None
        self._sleep = sleep
        self._clock = clock

    def _client(self) -> httpx.Client:
        if not settings.COMPUTE_RUNPOD_API_KEY:
            raise CloudComputeConfigError("Set COMPUTE_RUNPOD_API_KEY to a RunPod API key")
        if self._http is None:
            self._http = httpx.Client(
                base_url=settings.COMPUTE_RUNPOD_API_URL.rstrip("/"),
                headers={"Authorization": f"Bearer {settings.COMPUTE_RUNPOD_API_KEY}"},
                timeout=HTTP_TIMEOUT_SECONDS,
                transport=self._transport,
            )
        return self._http

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self._client().request(method, path, json=body)
            response.raise_for_status()
            if not response.content:
                return {}
            data = response.json()
        except httpx.HTTPError as exc:
            raise http_error("RunPod", exc) from exc
        except ValueError as exc:
            raise CloudComputeError(f"RunPod sent an unreadable answer to {method} {path}") from exc
        return data if isinstance(data, dict) else {}

    def provision(self, spec: ProvisionSpec, join: JoinCommand) -> CloudMachine:
        if not spec.instance_type:
            raise CloudComputeConfigError("Give the RunPod GPU type (e.g. NVIDIA GeForce RTX 4090)")
        if not settings.COMPUTE_WORKER_IMAGE:
            raise CloudComputeConfigError("Set COMPUTE_WORKER_IMAGE to the worker image RunPod pulls")
        name = f"modelwright-{secrets.token_hex(4)}"
        machine_id = f"runpod-{name}"
        body: dict[str, Any] = {
            "name": name,
            "image": settings.COMPUTE_WORKER_IMAGE,
            "gpu": {"id": spec.instance_type, "count": spec.gpu_count},
            "cloud": settings.COMPUTE_RUNPOD_CLOUD,
            "disk": settings.COMPUTE_RUNPOD_DISK_GB,
            "cmd": ["sh", "-c", f"{join.command} --node-id {shlex.quote(machine_id)}"],
            "env": join.env,  # the secrets: the pod's environment, not its command (ISS-0453)
        }
        if spec.region:
            body["dataCenterIds"] = [spec.region]
        pod = self._call("POST", "/pods", body)
        pod_id = str(pod.get("id") or "")
        if not pod_id:
            raise CloudComputeError("RunPod created no pod")
        logger.info("Created RunPod pod %s (%s x%d)", pod_id, spec.instance_type, spec.gpu_count)
        try:
            self._wait_running(pod_id)
        except Exception:
            self._delete(pod_id)  # never leave a billed pod behind a failed provisioning
            raise
        return CloudMachine(
            id=f"cm_{secrets.token_hex(6)}",
            provider=self.id,
            host=pod_id,
            machine_id=machine_id,
            gpu_count=spec.gpu_count,
            gpu_hour_rate=spec.gpu_hour_rate,
            label=spec.label,
            instance_id=pod_id,
        )

    def _wait_running(self, pod_id: str) -> None:
        deadline = self._clock() + START_SECONDS
        while True:
            status = str(self._call("GET", f"/pods/{pod_id}").get("status") or "")
            if status == "RUNNING":
                return
            if status in _FAILED:
                raise CloudComputeError(f"RunPod pod {pod_id} is {status.lower()}")
            if self._clock() > deadline:
                raise CloudComputeError(f"RunPod pod {pod_id} was not running after {START_SECONDS // 60} min")
            self._sleep(POLL_SECONDS)

    def _delete(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{pod_id}")
        except CloudComputeError as exc:
            if f"HTTP {_HTTP_NOT_FOUND}" in str(exc):
                return  # already gone
            logger.error("Could not delete RunPod pod %s; delete it in RunPod's console: %s", pod_id, exc)
            raise

    def terminate(self, machine: CloudMachine) -> None:
        if not machine.instance_id:
            raise CloudComputeError(f"Machine {machine.id} has no RunPod pod id to delete")
        self._delete(machine.instance_id)
