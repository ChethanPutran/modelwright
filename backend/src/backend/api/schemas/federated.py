"""Request and response models of the federated routes (contracts from docs/design/d21, screen "Federated").

The read models are the d21 contracts; ``FederatedJobCreate`` is the write the screen needs and the contract did not
list, and ``proximal_mu`` joins the settings (the FedProx strength). Defaults and limits come from
``core/engines/ml/federated/config.py`` through ``GET /federated/options``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.core.engines.ml.federated.config import (
    MAX_ROUNDS,
    MAX_SAMPLES_PER_SITE,
    MAX_SITES,
    MIN_SAMPLES_PER_SITE,
    MIN_SITES,
)


class FederatedContribution(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "site_id": "site_district",
        "site_name": "District Hospital",
        "samples_used": 1840,
        "weight": 0.15,
        "local_loss": 0.58,
        "update_norm": 1.31,
        "status": "included_late",
        "late_by_seconds": 300,
    }
    site_id: str
    site_name: str
    samples_used: int
    weight: float
    local_loss: float
    update_norm: float
    status: Literal["included", "included_late", "excluded"]
    late_by_seconds: int | None = Field(None)


class FederatedJob(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "fj_01",
        "name": "retina-fed",
        "preview": True,
        "model_label": "ResNet-18",
        "model_graph_id": "mg_retina_resnet18",
        "coordinator": "lab workstation",
        "site_noun": "hospital site",
        "sample_noun": "images",
        "privacy_note": "Patient images never leave the sites. Each site trains locally and sends only model updates, "
        "which are combined with secure aggregation.",
        "status": "running",
        "round": 14,
        "settings": {
            "aggregation": "fedavg",
            "rounds": 50,
            "client_fraction": 1.0,
            "local_epochs": 2,
            "proximal_mu": 0.01,
            "secure_aggregation": True,
            "differential_privacy": {"enabled": True, "epsilon": 8.0, "delta": 1e-05, "clip_norm": 1.0},
        },
        "epsilon_spent": 3.1,
        "sites": [
            {
                "id": "site_stmary",
                "name": "St. Mary’s Eye Hospital",
                "location": "Bengaluru",
                "status": "connected",
                "local_samples": 3240,
                "last_round": 14,
                "last_seen_at": "2026-12-18T10:56:00Z",
                "hardware": "1× A100",
            },
            {
                "id": "site_cityretina",
                "name": "City Retina Clinic",
                "location": "Chennai",
                "status": "connected",
                "local_samples": 1870,
                "last_round": 14,
                "last_seen_at": "2026-12-18T10:54:00Z",
                "hardware": "1× RTX 4090",
            },
            {
                "id": "site_district",
                "name": "District Hospital",
                "location": "Mysuru",
                "status": "slow",
                "local_samples": 920,
                "last_round": 14,
                "last_seen_at": "2026-12-18T10:49:00Z",
                "hardware": "1× T4",
            },
        ],
        "created_at": "2026-12-17T08:00:00Z",
        "as_of": "2026-12-18T11:00:00Z",
    }
    id: str
    name: str
    preview: bool = Field(description="feature is a preview")
    model_label: str
    model_graph_id: str | None = Field(None)
    coordinator: str = Field(description="where the coordinator runs")
    site_noun: str = Field("site", description="What a site is, for the subtitle ('3 hospital sites')")
    sample_noun: str = Field("samples", description="What a site's samples are ('Local images')")
    privacy_note: str | None = Field(None, description="Where the data stays, shown as the banner above the sites")
    status: Literal["pending", "running", "paused", "completed", "stopped", "failed"]
    round: int
    settings: FederatedSettings
    epsilon_spent: float | None = Field(None)
    sites: list[FederatedSite]
    created_at: datetime
    as_of: datetime | None = Field(
        None, description="when the server read this state; relative times such as '4 m ago' count from it"
    )


class FederatedOptions(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "aggregation": [
            {
                "value": "fedavg",
                "label": "FedAvg",
                "description": "Weighted average of site updates",
                "disabled": False,
            },
            {
                "value": "fedprox",
                "label": "FedProx",
                "description": "Adds a proximal term for uneven sites",
                "disabled": False,
            },
        ],
        "defaults": {
            "aggregation": "fedavg",
            "rounds": 50,
            "client_fraction": 1.0,
            "local_epochs": 2,
            "proximal_mu": 0.01,
            "secure_aggregation": True,
            "differential_privacy": {"enabled": True, "epsilon": 8.0, "delta": 1e-05, "clip_norm": 1.0},
        },
        "limits": {
            "rounds": {"min": 1, "max": 1000, "step": 1},
            "client_fraction": {"min": 0.1, "max": 1.0, "step": 0.1},
        },
        "privacy_toggles": [
            {
                "key": "secure_aggregation",
                "label": "Secure aggregation",
                "description": "The coordinator sees only the combined update",
            },
            {
                "key": "differential_privacy",
                "label": "Differential privacy",
                "description": "Noise added to each site update, clip norm 1.0",
            },
        ],
    }
    aggregation: list[FederatedOptionsAggregationItem]
    defaults: FederatedSettings
    limits: dict[str, FederatedOptionsLimits]
    privacy_toggles: list[FederatedOptionsPrivacyTogglesItem]


class FederatedOptionsAggregationItem(Contract):
    value: str
    label: str
    description: str
    disabled: bool


class FederatedOptionsLimits(Contract):
    min: float
    max: float
    step: float


class FederatedOptionsPrivacyTogglesItem(Contract):
    key: str
    label: str
    description: str


class FederatedRound(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"round": 14, "global_accuracy": 0.86, "finished_at": "2026-12-18T10:56:00Z"}
    round: int
    global_accuracy: float | None = Field(None, description="weighted over sites' held-out splits")
    global_loss: float | None = Field(None)
    finished_at: datetime | None = Field(None)


class FederatedSettings(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "aggregation": "fedavg",
        "rounds": 50,
        "client_fraction": 1.0,
        "local_epochs": 2,
        "proximal_mu": 0.01,
        "secure_aggregation": True,
        "differential_privacy": {"enabled": True, "epsilon": 8.0, "delta": 1e-05, "clip_norm": 1.0},
    }
    aggregation: Literal["fedavg", "fedprox"] = Field(description="one of FederatedOptions.aggregation values")
    rounds: int = Field(ge=1, le=MAX_ROUNDS)
    client_fraction: float = Field(ge=0.1, le=1.0)
    local_epochs: int = Field(ge=1, le=20)
    proximal_mu: float = Field(0.01, ge=0, le=10, description="FedProx pull toward the global model")
    secure_aggregation: bool = Field(description="simulated: the aggregator reads only the combined update")
    differential_privacy: FederatedSettingsDifferentialPrivacy


class FederatedSettingsDifferentialPrivacy(Contract):
    enabled: bool
    epsilon: float = Field(gt=0, le=1000)
    delta: float = Field(gt=0, lt=1)
    clip_norm: float = Field(gt=0, le=100)


class FederatedSite(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "site_district",
        "name": "District Hospital",
        "location": "Mysuru",
        "status": "slow",
        "local_samples": 920,
        "last_round": 14,
        "last_seen_at": "2026-12-18T10:49:00Z",
        "hardware": "1× T4",
    }
    id: str
    name: str
    location: str | None = Field(None)
    status: Literal["connected", "slow", "disconnected"]
    local_samples: int
    last_round: int | None = Field(None)
    last_seen_at: datetime | None = Field(None)
    hardware: str | None = Field(None)


class FederatedSiteSpec(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "St. Mary's", "location": "Bengaluru", "local_samples": 400}
    name: str = Field(min_length=1, max_length=120)
    location: str | None = Field(None, max_length=120)
    local_samples: int = Field(300, ge=MIN_SAMPLES_PER_SITE, le=MAX_SAMPLES_PER_SITE)
    hardware: str | None = Field(None, max_length=120)


class FederatedJobCreate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "demo-fed", "site_count": 3, "seed": 0}
    name: str = Field(min_length=1, max_length=120)
    sites: list[FederatedSiteSpec] | None = Field(None, description="named sites; otherwise site_count default ones")
    site_count: int = Field(3, ge=MIN_SITES, le=MAX_SITES)
    settings: FederatedSettings | None = Field(None, description="defaults from GET /federated/options")
    seed: int = Field(0, ge=0)
    backend: Literal["builtin", "flower"] = Field("builtin", description="'flower' needs the flwr package")


FederatedContribution.model_rebuild()
FederatedJob.model_rebuild()
FederatedJobCreate.model_rebuild()
FederatedOptions.model_rebuild()
FederatedOptionsAggregationItem.model_rebuild()
FederatedOptionsLimits.model_rebuild()
FederatedOptionsPrivacyTogglesItem.model_rebuild()
FederatedRound.model_rebuild()
FederatedSettings.model_rebuild()
FederatedSettingsDifferentialPrivacy.model_rebuild()
FederatedSite.model_rebuild()
FederatedSiteSpec.model_rebuild()
