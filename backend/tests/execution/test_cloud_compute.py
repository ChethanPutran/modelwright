"""Cloud GPU machines: provisioning through a fake SSH client, the catalog and the price in the cost report."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from first_party_plugins import without_plugin_entries

from backend.core.pipeline.compute import costs
from backend.core.pipeline.compute.cloud import registry, ssh_gpu
from backend.core.pipeline.compute.cloud.base import (
    CloudComputeConfigError,
    CloudComputeError,
    CloudMachine,
    ProvisionSpec,
)
from backend.core.pipeline.compute.cloud.provisioning import CloudMachineStore, provision_machine, terminate_machine
from backend.core.platform.config import settings


class FakeSsh:
    def __init__(self, fail_on: str | None = None) -> None:
        self.commands: list[str] = []
        self.stdin: dict[str, str] = {}  # command -> what was written to its stdin
        self.fail_on = fail_on

    def run(self, host: str, user: str, key_path: str, command: str, stdin: str = "") -> tuple[int, str, str]:
        self.commands.append(command)
        if stdin:
            self.stdin[command] = stdin
        if self.fail_on and self.fail_on in command:
            return 1, "", "boom"
        if command == "hostname":
            return 0, "gpu-box-1\n", ""
        if command.startswith("nohup"):
            return 0, "4242\n", ""
        return 0, "", ""


class FakeRegistrations:
    async def add(self, *args: object) -> None:
        self.added = args


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ORCHESTRATION_BACKEND", "shared_memory")
    monkeypatch.setattr(settings, "COMPUTE_CLOUD_SSH_KEY_PATH", "/keys/id")
    monkeypatch.setattr(settings, "REDIS_URL", "redis://:pw@10.0.0.2:6379/0")


def test_provision_starts_the_worker_with_a_join_token_and_prices_the_machine(tmp_path: Path) -> None:
    ssh, store = FakeSsh(), CloudMachineStore(tmp_path / "m.json")
    machine = asyncio.run(
        provision_machine(
            "ssh", ProvisionSpec(host="203.0.113.5", gpu_hour_rate=1.5), FakeRegistrations(), "u1", store, client=ssh
        )  # type: ignore[arg-type]
    )
    assert (
        machine.machine_id == "gpu-box-1" and machine.process_id == "4242" and machine.registration_id.startswith("mr_")
    )
    # The secrets go over stdin into a private file (the platform's own command keeps the password); the start
    # command only reads and deletes that file, so no command line on the machine shows them (ISS-0453).
    write, start = ssh.commands[1], ssh.commands[2]
    assert write == f"umask 077 && cat > {ssh_gpu.JOIN_ENV_FILE}"
    assert "MW_JOIN_TOKEN=mwj_" in ssh.stdin[write] and "REDIS_URL=redis://:pw@10.0.0.2:6379/0" in ssh.stdin[write]
    assert "mwj_" not in start and ":pw@" not in start and "node-agent" in start
    assert (
        start.index(f". {ssh_gpu.JOIN_ENV_FILE}")
        < start.index(f"rm -f {ssh_gpu.JOIN_ENV_FILE}")
        < start.index("node-agent")
    )
    assert store.all()[0].gpu_hour_rate == 1.5


def test_cost_report_rates_include_provisioned_machines_and_settings_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CloudMachineStore(tmp_path / "m.json")
    asyncio.run(
        provision_machine(
            "ssh", ProvisionSpec(host="h", gpu_hour_rate=1.5), FakeRegistrations(), "u1", store, client=FakeSsh()
        )  # type: ignore[arg-type]
    )
    from backend.core.pipeline.compute.cloud import provisioning

    monkeypatch.setattr(provisioning, "_store", store)
    assert costs.machine_rates()["gpu-box-1"] == 1.5
    monkeypatch.setattr(settings, "COMPUTE_MACHINE_RATES", ["gpu-box-1=9"])
    assert costs.machine_rates()["gpu-box-1"] == 9.0


def test_terminate_stops_the_worker_and_keeps_the_price(tmp_path: Path) -> None:
    ssh, store = FakeSsh(), CloudMachineStore(tmp_path / "m.json")
    machine = asyncio.run(
        provision_machine(
            "ssh", ProvisionSpec(host="h", gpu_hour_rate=2.0), FakeRegistrations(), "u1", store, client=ssh
        )  # type: ignore[arg-type]
    )
    done = asyncio.run(terminate_machine(machine.id, store, client=ssh))
    assert ssh.commands[-1] == f"kill 4242; {ssh_gpu.STOP_UNITS_COMMAND}" and done.status == "terminated"
    from backend.core.pipeline.compute.cloud.provisioning import machine_rates

    assert machine_rates(store) == {"gpu-box-1": 2.0}


def test_failures_are_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CloudMachineStore(tmp_path / "m.json")
    with pytest.raises(CloudComputeError, match=r"exit 1.*boom"):
        asyncio.run(
            provision_machine(
                "ssh", ProvisionSpec(host="h"), FakeRegistrations(), "u", store, client=FakeSsh(fail_on="hostname")
            )
        )  # type: ignore[arg-type]
    monkeypatch.setattr(settings, "COMPUTE_CLOUD_SSH_KEY_PATH", "")
    with pytest.raises(CloudComputeConfigError, match="COMPUTE_CLOUD_SSH_KEY_PATH"):
        asyncio.run(
            provision_machine("ssh", ProvisionSpec(host="h"), FakeRegistrations(), "u", store, client=FakeSsh())
        )  # type: ignore[arg-type]
    with pytest.raises(CloudComputeConfigError, match="Unknown"):
        registry.get_target("nope")
    assert store.all() == []


@pytest.fixture
def no_plugin() -> Iterator[None]:
    with without_plugin_entries("compute_provider"):
        yield


def test_a_machine_of_a_provider_whose_plugin_is_gone_is_kept_and_names_the_plugin(
    tmp_path: Path, no_plugin: None
) -> None:
    store = CloudMachineStore(tmp_path / "m.json")
    store.add(CloudMachine(id="m1", provider="runpod", host="", machine_id="runpod-a", gpu_count=1, gpu_hour_rate=0.7))
    with pytest.raises(CloudComputeConfigError, match="Clouds plugin"):
        asyncio.run(terminate_machine("m1", store))
    assert store.all()[0].status == "running"  # it still runs, and is billed, at the provider


def test_catalog_lists_the_targets_with_their_state_and_fields(
    monkeypatch: pytest.MonkeyPatch, no_plugin: None
) -> None:
    rows = {r["id"]: r for r in registry.catalog()}
    assert set(rows) == {"ssh", "lambda", "runpod"} and rows["ssh"]["state"] in ("available", "unavailable")
    assert rows["lambda"]["state"] == rows["runpod"]["state"] == "unavailable"  # their plugin is not there
    assert "Clouds plugin" in rows["runpod"]["reason"] and rows["runpod"]["fields"] == []
    assert [f["key"] for f in rows["ssh"]["fields"]] == ["host", "user"]
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert {r["id"]: r for r in registry.catalog()}["ssh"]["state"] == "unavailable"


class LocalShell:
    """Runs the target's commands in a real shell with HOME in a temporary folder (the machine, here)."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.modes: list[int] = []  # the join file's mode after each command that wrote it

    def run(self, host: str, user: str, key_path: str, command: str, stdin: str = "") -> tuple[int, str, str]:
        import subprocess

        done = subprocess.run(  # the target's own commands, in a temporary HOME
            ["/bin/sh", "-c", command],
            input=stdin,
            capture_output=True,
            text=True,
            env={"HOME": str(self.home), "PATH": "/usr/bin:/bin"},
            check=False,
        )
        if (written := self.home / ".modelwright-join.env").exists():
            self.modes.append(written.stat().st_mode & 0o777)
        return done.returncode, done.stdout, done.stderr


def test_the_join_secrets_reach_the_agent_through_a_private_file_that_is_then_deleted(tmp_path: Path) -> None:
    import time

    from backend.core.pipeline.compute.cloud.base import JoinCommand

    seen = tmp_path / "seen"
    command = f"env > {seen}; cat /proc/$$/cmdline > {seen}.args"
    join = JoinCommand(env={"MW_JOIN_TOKEN": "mwj_s3cret", "REDIS_URL": "redis://:p w'd@h:6379/0"}, command=command)
    shell = LocalShell(tmp_path)
    ssh_gpu.SshGpuTarget(client=shell).provision(ProvisionSpec(host="localhost"), join)
    for _ in range(50):  # the agent runs detached
        if seen.with_suffix(".args").exists() and seen.exists():
            break
        time.sleep(0.1)
    env = seen.read_text()
    assert "MW_JOIN_TOKEN=mwj_s3cret" in env and "REDIS_URL=redis://:p w'd@h:6379/0" in env  # quoting survives
    assert shell.modes[0] == 0o600  # only the user could read it
    assert not (tmp_path / ".modelwright-join.env").exists()  # and it is gone
    assert "s3cret" not in seen.with_suffix(".args").read_text()  # nor on the agent's command line


def test_an_ssh_machine_installs_the_worker_package_first_when_one_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ssh = FakeSsh()
    asyncio.run(
        provision_machine(
            "ssh",
            ProvisionSpec(host="h"),
            FakeRegistrations(),
            "u1",
            CloudMachineStore(tmp_path / "a.json"),
            client=ssh,
        )  # type: ignore[arg-type]
    )
    assert "pip install" not in ssh.commands[-1]  # no package: the machine has the repository
    monkeypatch.setattr(
        settings, "COMPUTE_WORKER_PACKAGE", "backend @ https://example.com/backend-1.0.0-py3-none-any.whl"
    )
    ssh = FakeSsh()
    asyncio.run(
        provision_machine(
            "ssh",
            ProvisionSpec(host="h"),
            FakeRegistrations(),
            "u1",
            CloudMachineStore(tmp_path / "b.json"),
            client=ssh,
        )  # type: ignore[arg-type]
    )
    start = ssh.commands[-1]
    assert start.index("pip install") < start.index("example.com/backend-1.0.0") < start.index("node-agent")


def test_a_new_machines_host_key_is_pinned_and_a_reused_address_forgotten(tmp_path: Path) -> None:
    from backend.core.pipeline.compute.cloud.ssh_gpu import forget_host, pin_host_key

    known = tmp_path / "compute_known_hosts"
    pin_host_key("198.51.100.7", "ssh-ed25519", "AAAAold", known)
    pin_host_key("198.51.100.8", "ssh-ed25519", "AAAAother", known)
    assert oct(known.stat().st_mode & 0o777) == "0o600"
    forget_host("198.51.100.7", known)  # a new instance got the address of a deleted one
    assert known.read_text(encoding="utf-8") == "198.51.100.8 ssh-ed25519 AAAAother\n"
    forget_host("203.0.113.9", tmp_path / "missing")  # nothing pinned yet: no error


def test_the_pinning_policy_checks_later_logins_against_the_pinned_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through paramiko itself: a key seen first is pinned; a different key for that host is refused afterwards."""
    paramiko = pytest.importorskip("paramiko")
    from backend.core.pipeline.compute.cloud import ssh_gpu

    monkeypatch.setattr(settings, "USER_CONFIG_PATH", str(tmp_path))
    key = paramiko.RSAKey.generate(1024)
    changed = paramiko.RSAKey.generate(1024)
    ssh_gpu.pin_host_key("198.51.100.7", key.get_name(), key.get_base64())
    client = paramiko.SSHClient()
    client.load_host_keys(str(ssh_gpu.known_hosts_path()))
    keys = client.get_host_keys()
    assert keys.check("198.51.100.7", key) and not keys.check("198.51.100.7", changed)
