"""The interface every cloud compute target implements, and the records it works with.

A target gets a GPU machine ready to take training steps: it starts the platform's pipeline worker on it with the
one-time join command (``compute/registration``), so the machine joins like any registered machine. Provider SDKs
and clients are imported inside the target, never at module import; a target whose client is missing reports itself
unavailable with the package to install. Credentials come from settings (a key file path), never from a request.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any, ClassVar

from pydantic import BaseModel, Field


class JoinCommand(BaseModel):
    """How a provisioned machine joins: ``env`` holds the secrets (the join token, the Redis address with its
    password), ``command`` starts the node agent. Targets hand ``env`` over out of band (a private file over SSH,
    the pod's environment), never on a command line other users of the machine can read (ISS-0453)."""

    env: dict[str, str]
    command: str


class CloudComputeError(RuntimeError):
    """A provider refused or failed a request (the message says what to do)."""


class CloudComputeConfigError(ValueError):
    """The provisioning request or settings are incomplete or invalid for the target."""


class Availability(BaseModel):
    available: bool
    reason: str = ""


class ProvisionSpec(BaseModel):
    """What the admin asks for: which machine and what it costs."""

    host: str = Field(default="", description="Address of the GPU machine the target logs in to (ssh)")
    instance_type: str = Field(default="", max_length=120, description="Provider machine or GPU type (lambda, runpod)")
    region: str = Field(default="", max_length=80, description="Provider region or data center (lambda, runpod)")
    user: str = Field(default="", description="Login user; empty uses COMPUTE_CLOUD_SSH_USER")
    gpu_count: int = Field(default=1, ge=1, le=64)
    gpu_hour_rate: float = Field(default=0.0, ge=0, description="Price per GPU-hour, feeds the cost report")
    label: str = Field(default="", max_length=80)


class CloudMachine(BaseModel):
    """A machine this platform provisioned; its worker's machine id keys its price in the cost report."""

    id: str
    provider: str
    host: str
    machine_id: str
    gpu_count: int
    gpu_hour_rate: float
    label: str = ""
    process_id: str = Field(default="", description="The worker process on the machine, to stop it again")
    instance_id: str = Field(default="", description="The provider's instance or pod, to delete it again")
    registration_id: str = ""
    status: str = "running"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CloudComputeTarget(ABC):
    """One provider of GPU machines."""

    id: ClassVar[str]
    label: ClassVar[str]
    required_settings: ClassVar[tuple[str, ...]] = ()
    required_package: ClassVar[str | None] = None
    # The ProvisionSpec fields this target asks for besides GPUs, price and label, for the Compute screen's form:
    # {key, label, required, placeholder, helperText}.
    fields: ClassVar[tuple[dict[str, Any], ...]] = ()

    @classmethod
    def availability(cls) -> Availability:
        """Whether this target can be used here (its client package is installed)."""
        if cls.required_package and importlib.util.find_spec(cls.required_package) is None:
            return Availability(
                available=False, reason=f"Install the {cls.required_package} package to use {cls.label}"
            )
        return Availability(available=True)

    @abstractmethod
    def provision(self, spec: ProvisionSpec, join: JoinCommand) -> CloudMachine:
        """Get the machine ready and start the worker with ``join`` (blocking); the record has no id yet in the
        store sense: the caller assigns ``registration_id``."""

    @abstractmethod
    def terminate(self, machine: CloudMachine) -> None:
        """Stop the worker (and release the machine where the provider bills by the hour)."""
