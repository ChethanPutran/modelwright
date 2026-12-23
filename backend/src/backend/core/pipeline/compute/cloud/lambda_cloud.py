"""Lambda Cloud GPU instances (D23 phase 7b): create an instance through Lambda's API, wait until it is active, then
start the worker on it over SSH like the ``ssh`` target; terminating stops the worker and deletes the instance.

- **API:** ``COMPUTE_LAMBDA_API_URL`` (``https://cloud.lambda.com/api/v1``) with ``COMPUTE_LAMBDA_API_KEY`` as a bearer
  token: ``POST /instance-operations/launch`` (``region_name``, ``instance_type_name``, ``ssh_key_names``, ``name``) →
  ``data.instance_ids``; ``GET /instances/{id}`` → ``data.status`` (booting, active, unhealthy, terminated,
  terminating, preempted) and ``data.ip``; ``POST /instance-operations/terminate`` (``instance_ids``).
- **SSH:** the instance gets the public key registered at Lambda as ``COMPUTE_LAMBDA_SSH_KEY_NAME``; the target logs in
  with the matching private key ``COMPUTE_CLOUD_SSH_KEY_PATH``. The instance is new, so its host key is pinned on
  first contact (its address comes from Lambda's API) in the platform's known_hosts and checked on every later login.
- **Worker:** a fresh instance has no platform: the start command installs ``COMPUTE_WORKER_PACKAGE`` into a venv
  first, then runs the join command (both in the background; the log is ``~/modelwright-worker.log``).

Proven against a faked HTTP API only (no Lambda account here); field names follow Lambda's API reference.
"""

from __future__ import annotations

import logging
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
from backend.core.pipeline.compute.cloud.ssh_gpu import ParamikoClient, SshClient, SshGpuTarget, forget_host
from backend.core.pipeline.compute.registration import install_command
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

HTTP_TIMEOUT_SECONDS = 30.0
BOOT_SECONDS = 15 * 60  # an instance not active by then is deleted again
POLL_SECONDS = 10.0
SSH_READY_SECONDS = 5 * 60  # sshd may take a while after the instance is active
_FAILED = {"unhealthy", "terminated", "terminating", "preempted"}


def http_error(provider: str, exc: httpx.HTTPError) -> CloudComputeError:
    """A provider HTTP failure as a readable error (the provider's message when it sent one)."""
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            body = exc.response.json()
        except ValueError:
            body = {}
        error = body.get("error") if isinstance(body, dict) else None
        detail = (
            (error.get("message") if isinstance(error, dict) else None)
            or (body.get("detail") if isinstance(body, dict) else None)
            or exc.response.text[:300]
        )
        return CloudComputeError(f"{provider} refused the request (HTTP {exc.response.status_code}): {detail}")
    return CloudComputeError(f"Could not reach {provider}: {exc}")


class LambdaCloudTarget(CloudComputeTarget):
    id: ClassVar[str] = "lambda"
    label: ClassVar[str] = "Lambda Cloud GPU instances"
    required_settings: ClassVar[tuple[str, ...]] = (
        "COMPUTE_LAMBDA_API_KEY",
        "COMPUTE_LAMBDA_SSH_KEY_NAME",
        "COMPUTE_CLOUD_SSH_KEY_PATH",
        "COMPUTE_WORKER_PACKAGE",
    )
    required_package: ClassVar[str | None] = "paramiko"
    fields: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "key": "instance_type",
            "label": "Instance type",
            "required": True,
            "placeholder": "gpu_1x_a10",
            "helperText": "Lambda's instance type name.",
        },
        {"key": "region", "label": "Region", "required": True, "placeholder": "us-east-1"},
    )

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        ssh: SshClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transport = transport  # tests: a fake API
        self._http: httpx.Client | None = None
        self._ssh = ssh
        self._sleep = sleep
        self._clock = clock

    def _client(self) -> httpx.Client:
        if not settings.COMPUTE_LAMBDA_API_KEY:
            raise CloudComputeConfigError("Set COMPUTE_LAMBDA_API_KEY to a Lambda Cloud API key")
        if self._http is None:
            self._http = httpx.Client(
                base_url=settings.COMPUTE_LAMBDA_API_URL.rstrip("/"),
                headers={"Authorization": f"Bearer {settings.COMPUTE_LAMBDA_API_KEY}"},
                timeout=HTTP_TIMEOUT_SECONDS,
                transport=self._transport,
            )
        return self._http

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self._client().request(method, path, json=body)
            response.raise_for_status()
            data = response.json().get("data")
        except httpx.HTTPError as exc:
            raise http_error("Lambda Cloud", exc) from exc
        except ValueError as exc:
            raise CloudComputeError(f"Lambda Cloud sent an unreadable answer to {method} {path}") from exc
        return data if isinstance(data, dict) else {}

    def _bootstrap(self) -> SshGpuTarget:
        return SshGpuTarget(client=self._ssh or ParamikoClient(pin_new_host_key=True))

    def provision(self, spec: ProvisionSpec, join: JoinCommand) -> CloudMachine:
        if not spec.instance_type or not spec.region:
            raise CloudComputeConfigError("Give the Lambda instance type (e.g. gpu_1x_a10) and region (e.g. us-east-1)")
        if not settings.COMPUTE_LAMBDA_SSH_KEY_NAME:
            raise CloudComputeConfigError("Set COMPUTE_LAMBDA_SSH_KEY_NAME to the SSH key registered at Lambda")
        install = install_command()
        if not install:
            raise CloudComputeConfigError(
                "Set COMPUTE_WORKER_PACKAGE: a new Lambda instance installs the worker from it"
            )
        launched = self._call(
            "POST",
            "/instance-operations/launch",
            {
                "region_name": spec.region,
                "instance_type_name": spec.instance_type,
                "ssh_key_names": [settings.COMPUTE_LAMBDA_SSH_KEY_NAME],
                "name": spec.label or "modelwright-worker",
            },
        )
        ids = launched.get("instance_ids") or []
        if not ids:
            raise CloudComputeError("Lambda Cloud launched no instance")
        instance_id = str(ids[0])
        logger.info("Launched Lambda instance %s (%s in %s)", instance_id, spec.instance_type, spec.region)
        try:
            ip = self._wait_active(instance_id)
            forget_host(ip)  # the address may have belonged to an earlier, deleted instance
            started = JoinCommand(env=join.env, command=f"{install} && {join.command}")
            machine = self._start_worker(spec.model_copy(update={"host": ip}), started)
        except Exception:
            self._delete(instance_id)  # never leave a billed instance behind a failed provisioning
            raise
        return machine.model_copy(update={"provider": self.id, "instance_id": instance_id})

    def _wait_active(self, instance_id: str) -> str:
        deadline = self._clock() + BOOT_SECONDS
        while True:
            instance = self._call("GET", f"/instances/{instance_id}")
            status = str(instance.get("status") or "")
            if status == "active" and instance.get("ip"):
                return str(instance["ip"])
            if status in _FAILED:
                raise CloudComputeError(f"Lambda instance {instance_id} is {status}")
            if self._clock() > deadline:
                raise CloudComputeError(f"Lambda instance {instance_id} was not active after {BOOT_SECONDS // 60} min")
            self._sleep(POLL_SECONDS)

    def _start_worker(self, spec: ProvisionSpec, join: JoinCommand) -> CloudMachine:
        deadline = self._clock() + SSH_READY_SECONDS
        while True:
            try:
                return self._bootstrap().provision(spec, join)
            except CloudComputeError as exc:
                if self._clock() > deadline:
                    raise
                logger.info("Waiting for SSH on %s: %s", spec.host, exc)
                self._sleep(POLL_SECONDS)

    def _delete(self, instance_id: str) -> None:
        try:
            self._call("POST", "/instance-operations/terminate", {"instance_ids": [instance_id]})
        except CloudComputeError as exc:
            logger.error("Could not delete Lambda instance %s; delete it in Lambda's console: %s", instance_id, exc)
            raise

    def terminate(self, machine: CloudMachine) -> None:
        if not machine.instance_id:
            raise CloudComputeError(f"Machine {machine.id} has no Lambda instance id to delete")
        if machine.process_id.isdigit():
            try:  # let the worker hand back its step first; the instance goes either way
                self._bootstrap().terminate(machine)
            except (CloudComputeError, CloudComputeConfigError) as exc:
                logger.warning("Could not stop the worker on %s before deleting it: %s", machine.host, exc)
        self._delete(machine.instance_id)
