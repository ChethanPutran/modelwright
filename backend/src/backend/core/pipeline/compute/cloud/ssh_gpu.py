"""A GPU machine reached over SSH (a rented cloud instance, a lab server): the target logs in with the key file
``COMPUTE_CLOUD_SSH_KEY_PATH``, reads the hostname (the worker's machine id) and starts the pipeline worker with the
one-time join command. ``paramiko`` is imported when a client is first needed; tests pass a fake ``SshClient``.
"""

from __future__ import annotations

import logging
import secrets
import shlex
from typing import Any, ClassVar, Protocol

from backend.core.pipeline.compute.cloud.base import (
    CloudComputeConfigError,
    CloudComputeError,
    CloudComputeTarget,
    CloudMachine,
    ProvisionSpec,
)
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

SSH_TIMEOUT_SECONDS = 30.0
WORKER_LOG = "~/modelwright-worker.log"
# Drains the workers the machine's node agent started (D23 §6.3): run after the agent is stopped.
STOP_UNITS_COMMAND = "python -m backend.core.pipeline.engine.orchestration.runner node-agent --stop-units"


class SshClient(Protocol):
    """What the target needs of SSH: run one command, get (exit status, stdout, stderr)."""

    def run(self, host: str, user: str, key_path: str, command: str) -> tuple[int, str, str]: ...


class ParamikoClient:
    """The real client (paramiko). ``accept_new_host_key``: trust the key of a machine this platform has just created
    through its provider's API (its address came from that API); otherwise the host must be in known_hosts."""

    def __init__(self, accept_new_host_key: bool = False) -> None:
        self.accept_new_host_key = accept_new_host_key

    def run(self, host: str, user: str, key_path: str, command: str) -> tuple[int, str, str]:
        import paramiko  # lazy: the platform runs without it

        client = paramiko.SSHClient()
        client.load_system_host_keys()
        policy = paramiko.AutoAddPolicy() if self.accept_new_host_key else paramiko.RejectPolicy()
        client.set_missing_host_key_policy(policy)
        try:
            client.connect(host, username=user, key_filename=key_path, timeout=SSH_TIMEOUT_SECONDS)
            _stdin, stdout, stderr = client.exec_command(command, timeout=SSH_TIMEOUT_SECONDS)
            return stdout.channel.recv_exit_status(), stdout.read().decode(), stderr.read().decode()
        except (OSError, paramiko.SSHException) as exc:
            raise CloudComputeError(f"Could not reach {host} over SSH: {exc}") from exc
        finally:
            client.close()


class SshGpuTarget(CloudComputeTarget):
    id: ClassVar[str] = "ssh"
    label: ClassVar[str] = "GPU machine over SSH"
    required_settings: ClassVar[tuple[str, ...]] = ("COMPUTE_CLOUD_SSH_KEY_PATH",)
    required_package: ClassVar[str | None] = "paramiko"
    fields: ClassVar[tuple[dict[str, Any], ...]] = (
        {
            "key": "host",
            "label": "Host",
            "required": True,
            "placeholder": "203.0.113.20",
            "helperText": "Must already be in the API host's known_hosts; the worker package or repository must be "
            "installed there.",
        },
        {"key": "user", "label": "User", "required": False, "helperText": "Empty uses COMPUTE_CLOUD_SSH_USER."},
    )

    def __init__(self, client: SshClient | None = None) -> None:
        self._client = client

    def _ssh(self) -> SshClient:
        if self._client is None:
            self._client = ParamikoClient()
        return self._client

    def _login(self, spec: ProvisionSpec) -> tuple[str, str]:
        if not settings.COMPUTE_CLOUD_SSH_KEY_PATH:
            raise CloudComputeConfigError("Set COMPUTE_CLOUD_SSH_KEY_PATH to the private key file used to log in")
        return spec.user or settings.COMPUTE_CLOUD_SSH_USER, settings.COMPUTE_CLOUD_SSH_KEY_PATH

    def _run(self, spec_host: str, user: str, key: str, command: str) -> str:
        status, out, err = self._ssh().run(spec_host, user, key, command)
        if status != 0:
            raise CloudComputeError(f"Command failed on {spec_host} (exit {status}): {err.strip() or out.strip()}")
        return out.strip()

    def provision(self, spec: ProvisionSpec, join_command: str) -> CloudMachine:
        if not spec.host:
            raise CloudComputeConfigError("Give the address of the GPU machine (host)")
        user, key = self._login(spec)
        hostname = self._run(spec.host, user, key, "hostname")
        # The command starts the node agent (its machine id is the hostname); it runs detached and prints its pid.
        start = f"nohup sh -c {shlex.quote(join_command)} > {WORKER_LOG} 2>&1 & echo $!"
        process_id = self._run(spec.host, user, key, start)
        logger.info("Started a worker on %s (machine %s, pid %s)", spec.host, hostname, process_id)
        return CloudMachine(
            id=f"cm_{secrets.token_hex(6)}",
            provider=self.id,
            host=spec.host,
            machine_id=hostname,
            gpu_count=spec.gpu_count,
            gpu_hour_rate=spec.gpu_hour_rate,
            label=spec.label,
            process_id=process_id,
        )

    def terminate(self, machine: CloudMachine) -> None:
        if not machine.process_id.isdigit():
            raise CloudComputeError(f"Machine {machine.id} has no worker process id to stop")
        user, key = self._login(ProvisionSpec(host=machine.host))
        # Stop the agent first (it would start drained workers again), then let each worker finish its step and exit.
        self._run(machine.host, user, key, f"kill {machine.process_id}; {STOP_UNITS_COMMAND}")
