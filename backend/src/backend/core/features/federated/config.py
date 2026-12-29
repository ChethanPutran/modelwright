"""Federated learning settings: the single source of defaults and limits (the options endpoint reads them)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_ROUNDS = 1000
MIN_SITES = 2
MAX_SITES = 20
MAX_SAMPLES_PER_SITE = 100_000
MIN_SAMPLES_PER_SITE = 20

Aggregation = Literal["fedavg", "fedprox"]
Backend = Literal["builtin", "flower"]


class DifferentialPrivacy(BaseModel):
    """Clip each site's update to ``clip_norm`` and add Gaussian noise sized for (``epsilon``, ``delta``) overall."""

    enabled: bool = False
    epsilon: float = Field(default=8.0, gt=0, le=1000)
    delta: float = Field(default=1e-5, gt=0, lt=1)
    clip_norm: float = Field(default=1.0, gt=0, le=100)


class FederatedConfig(BaseModel):
    """What a federated job runs with; changeable between rounds."""

    aggregation: Aggregation = "fedavg"
    rounds: int = Field(default=10, ge=1, le=MAX_ROUNDS)
    client_fraction: float = Field(default=1.0, ge=0.1, le=1.0)
    local_epochs: int = Field(default=1, ge=1, le=20)
    proximal_mu: float = Field(default=0.01, ge=0, le=10, description="FedProx pull toward the global model")
    secure_aggregation: bool = Field(
        default=False, description="simulated: the aggregator code reads only the sum of the sites' updates"
    )
    differential_privacy: DifferentialPrivacy = DifferentialPrivacy()


# Shown by GET /federated/options; ``disabled`` options are "coming soon".
AGGREGATION_OPTIONS = [
    {"value": "fedavg", "label": "FedAvg", "description": "Weighted average of site updates", "disabled": False},
    {
        "value": "fedprox",
        "label": "FedProx",
        "description": "Adds a proximal term for uneven sites",
        "disabled": False,
    },
]
LIMITS = {
    "rounds": {"min": 1, "max": MAX_ROUNDS, "step": 1},
    "client_fraction": {"min": 0.1, "max": 1.0, "step": 0.1},
    "local_epochs": {"min": 1, "max": 20, "step": 1},
}
PRIVACY_TOGGLES = [
    {
        "key": "secure_aggregation",
        "label": "Secure aggregation",
        "description": "Simulated: the aggregator reads only the combined update",
    },
    {
        "key": "differential_privacy",
        "label": "Differential privacy",
        "description": "Each update is clipped and Gaussian noise is added to the combined update",
    },
]


class SiteSpec(BaseModel):
    """One simulated site: its name and how many samples it holds."""

    name: str = Field(min_length=1, max_length=120)
    location: str | None = Field(default=None, max_length=120)
    local_samples: int = Field(default=300, ge=MIN_SAMPLES_PER_SITE, le=MAX_SAMPLES_PER_SITE)
    hardware: str | None = Field(default=None, max_length=120)
