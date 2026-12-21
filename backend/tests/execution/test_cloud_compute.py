"""Cloud GPU machines: provisioning through a fake SSH client, the catalog and the price in the cost report."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.core.pipeline.compute import costs
from backend.core.pipeline.compute.cloud import registry, ssh_gpu
from backend.core.pipeline.compute.cloud.base import CloudComputeConfigError, CloudComputeError, ProvisionSpec
from backend.core.pipeline.compute.cloud.provisioning import CloudMachineStore, provision_machine, terminate_machine
from backend.core.platform.config import settings


class FakeSsh:
    def __init__(self, fail_on: str | None = None) -> None:
        self.commands: list[str] = []
        self.fail_on = fail_on

    def run(self, host: str, user: str, key_path: str, command: str) -> tuple[int, str, str]:
        self.commands.append(command)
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
    start = ssh.commands[1]
    assert (
        "MW_JOIN_TOKEN=mwj_" in start and "redis://:pw@10.0.0.2" in start
    )  # the platform's own command keeps the password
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


def test_catalog_lists_the_targets_with_their_state_and_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = {r["id"]: r for r in registry.catalog()}
    assert set(rows) == {"ssh", "lambda", "runpod"} and rows["ssh"]["state"] in ("available", "unavailable")
    assert [f["key"] for f in rows["ssh"]["fields"]] == ["host", "user"]
    assert [f["key"] for f in rows["lambda"]["fields"]] == ["instance_type", "region"]
    assert rows["runpod"]["state"] == "available" and "COMPUTE_RUNPOD_API_KEY" in rows["runpod"]["required_settings"]
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert {r["id"]: r for r in registry.catalog()}["ssh"]["state"] == "unavailable"
