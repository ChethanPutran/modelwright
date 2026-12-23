"""A GPU machine reached over SSH (a rented cloud instance, a lab server): the target logs in with the key file
``COMPUTE_CLOUD_SSH_KEY_PATH``, reads the hostname (the worker's machine id) and starts the pipeline worker with the
one-time join command. ``paramiko`` is imported when a client is first needed; tests pass a fake ``SshClient``.
"""

from __future__ import annotations

import logging
import secrets
import shlex
from pathlib import Path
from typing import Any, ClassVar, Protocol

from backend.core.pipeline.compute.cloud.base import (
    CloudComputeConfigError,
    CloudComputeError,
    CloudComputeTarget,
    CloudMachine,
    JoinCommand,
    ProvisionSpec,
)
from backend.core.pipeline.compute.registration import install_command
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

SSH_TIMEOUT_SECONDS = 30.0
WORKER_LOG = "~/modelwright-worker.log"
# The join secrets, written over stdin with umask 077; the start command reads the file and deletes it.
JOIN_ENV_FILE = "~/.modelwright-join.env"
# Drains the workers the machine's node agent started (D23 §6.3): run after the agent is stopped.
STOP_UNITS_COMMAND = "python -m backend.core.pipeline.engine.orchestration.runner node-agent --stop-units"


class SshClient(Protocol):
    """What the target needs of SSH: run one command with ``stdin``, get (exit status, stdout, stderr)."""

    def run(self, host: str, user: str, key_path: str, command: str, stdin: str = "") -> tuple[int, str, str]: ...


KNOWN_HOSTS_FILE_NAME = "compute_known_hosts"


def known_hosts_path() -> Path:
    """The platform's own known_hosts: the keys of machines it created and pinned on first contact."""
    return Path(settings.USER_CONFIG_PATH) / KNOWN_HOSTS_FILE_NAME


def forget_host(host: str, path: Path | None = None) -> None:
    """Drop a pinned key: a provider may give a new machine an address an earlier, deleted one had."""
    path = path or known_hosts_path()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return
    kept = [line for line in lines if line.split(" ", 1)[0] not in (host, f"[{host}]:22")]
    if len(kept) != len(lines):
        path.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")


def pin_host_key(host: str, key_type: str, key_base64: str, path: Path | None = None) -> None:
    """Remember a new machine's key; later connections are checked against it."""
    path = path or known_hosts_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(f"{host} {key_type} {key_base64}\n")
    path.chmod(0o600)


class _PinNewHostKey:
    """A paramiko missing-host-key policy (paramiko only calls ``missing_host_key``): pin the key of a new machine."""

    def missing_host_key(self, client: Any, hostname: str, key: Any) -> None:
        client.get_host_keys().add(hostname, key.get_name(), key)
        pin_host_key(hostname, key.get_name(), key.get_base64())
        logger.info("Pinned the SSH host key of new machine %s (%s)", hostname, key.get_name())


class ParamikoClient:
    """The real client (paramiko). Hosts are checked against the system's known_hosts and the platform's own
    (``known_hosts_path``). ``pin_new_host_key``: for a machine this platform has just created through its provider's
    API (its address came from that API), the key seen on first contact is pinned there instead of refused; every
    later connection must present the same key."""

    def __init__(self, pin_new_host_key: bool = False) -> None:
        self.pin_new_host_key = pin_new_host_key

    def run(self, host: str, user: str, key_path: str, command: str, stdin: str = "") -> tuple[int, str, str]:
        import paramiko  # lazy: the platform runs without it

        client = paramiko.SSHClient()
        client.load_system_host_keys()
        known = known_hosts_path()
        if known.exists():
            client.load_host_keys(str(known))
        client.set_missing_host_key_policy(_PinNewHostKey() if self.pin_new_host_key else paramiko.RejectPolicy())
        try:
            client.connect(host, username=user, key_filename=key_path, timeout=SSH_TIMEOUT_SECONDS)
            channel_in, stdout, stderr = client.exec_command(command, timeout=SSH_TIMEOUT_SECONDS)
            if stdin:
                channel_in.write(stdin)
            channel_in.channel.shutdown_write()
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
            "helperText": "Must already be in the API host's known_hosts. The worker is installed from "
            "COMPUTE_WORKER_PACKAGE when it is set; otherwise the repository must be installed there.",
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

    def _run(self, spec_host: str, user: str, key: str, command: str, stdin: str = "") -> str:
        status, out, err = self._ssh().run(spec_host, user, key, command, stdin)
        if status != 0:
            raise CloudComputeError(f"Command failed on {spec_host} (exit {status}): {err.strip() or out.strip()}")
        return out.strip()

    def provision(self, spec: ProvisionSpec, join: JoinCommand) -> CloudMachine:
        if not spec.host:
            raise CloudComputeConfigError("Give the address of the GPU machine (host)")
        user, key = self._login(spec)
        hostname = self._run(spec.host, user, key, "hostname")
        # The secrets go over stdin into a file only the user can read, never into a command line (ISS-0453).
        env_text = "".join(f"{name}={shlex.quote(value)}\n" for name, value in join.env.items())
        self._run(spec.host, user, key, f"umask 077 && cat > {JOIN_ENV_FILE}", env_text)
        # The command loads and deletes the file, then starts the node agent (its machine id is the hostname); it
        # runs detached and prints its pid.
        command = join.command
        if install := install_command():  # the worker package, so the machine needs no checkout (ISS-0415)
            command = f"{install} && {command}"
        script = f"set -a && . {JOIN_ENV_FILE} && rm -f {JOIN_ENV_FILE} && set +a && {command}"
        start = f"nohup sh -c {shlex.quote(script)} > {WORKER_LOG} 2>&1 & echo $!"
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
