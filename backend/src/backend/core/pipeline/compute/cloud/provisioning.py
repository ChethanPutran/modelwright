"""Provision a cloud GPU machine and keep the record of it (``compute_cloud_machines.json`` next to the quotas).

``provision_machine`` creates a one-time join token (so the machine joins as a registered machine), lets the target
start the worker with it, and stores the machine with its price. ``machine_rates`` feeds ``compute/costs``: the
machine's price per GPU-hour applies to the steps its worker runs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.core.pipeline.compute.cloud.base import CloudComputeError, CloudMachine, ProvisionSpec
from backend.core.pipeline.compute.cloud.registry import get_target
from backend.core.pipeline.compute.registration import create_registration
from backend.core.pipeline.compute.registration_store import RegistrationStore
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

MACHINES_FILE_NAME = "compute_cloud_machines.json"


class CloudMachineStore:
    """The provisioned machines in a JSON file."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path or Path(settings.USER_CONFIG_PATH) / MACHINES_FILE_NAME

    def _read(self) -> list[CloudMachine]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            logger.error("Could not read cloud machines from %s: %s", self.path, exc)
            return []
        found: list[CloudMachine] = []
        for entry in raw if isinstance(raw, list) else []:
            try:
                found.append(CloudMachine.model_validate(entry))
            except ValidationError as exc:
                logger.error("Ignoring a cloud machine record: %s", exc)
        return found

    def _write(self, machines: list[CloudMachine]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps([m.model_dump(mode="json") for m in machines], indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def all(self) -> list[CloudMachine]:
        with self._lock:
            return self._read()

    def add(self, machine: CloudMachine) -> None:
        with self._lock:
            self._write([*self._read(), machine])

    def get(self, machine_id: str) -> CloudMachine | None:
        return next((m for m in self.all() if m.id == machine_id), None)

    def update(self, machine: CloudMachine) -> None:
        with self._lock:
            self._write([machine if m.id == machine.id else m for m in self._read()])


_store: CloudMachineStore | None = None


def get_cloud_machine_store() -> CloudMachineStore:
    global _store
    if _store is None:
        _store = CloudMachineStore()
    return _store


def machine_rates(store: CloudMachineStore | None = None) -> dict[str, float]:
    """{machine id: price per GPU-hour} of every provisioned machine, terminated ones too: steps that ran on them
    keep their price in the cost report."""
    return {m.machine_id: m.gpu_hour_rate for m in (store or get_cloud_machine_store()).all()}


async def provision_machine(
    target_id: str,
    spec: ProvisionSpec,
    registrations: RegistrationStore,
    created_by_id: str,
    store: CloudMachineStore | None = None,
    **target_dependencies: Any,
) -> CloudMachine:
    """Provision ``spec`` with the target; the machine then joins the worker queue with its one-time token."""
    target = get_target(target_id, **target_dependencies)
    created = await create_registration(registrations, created_by_id, reveal_credentials=True)
    machine = await asyncio.to_thread(target.provision, spec, created["command"])
    machine.registration_id = created["registration_id"]
    (store or get_cloud_machine_store()).add(machine)
    return machine


async def terminate_machine(
    machine_id: str, store: CloudMachineStore | None = None, **target_dependencies: Any
) -> CloudMachine:
    """Stop a provisioned machine's worker and mark it terminated (its rate no longer applies)."""
    machines = store or get_cloud_machine_store()
    machine = machines.get(machine_id)
    if machine is None:
        raise CloudComputeError(f"No cloud machine {machine_id}")
    await asyncio.to_thread(get_target(machine.provider, **target_dependencies).terminate, machine)
    machine.status = "terminated"
    machines.update(machine)
    return machine
