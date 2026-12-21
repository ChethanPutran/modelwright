"""Planned contracts: admin screens (docs/design/d21-screen-api-contracts.md)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from fastapi import APIRouter
from pydantic import Field

from backend.api.planned.base import planned
from backend.api.schemas.audit import (
    AuditActionOption,
    AuditChange,
    AuditEvent,
    AuditEventDetail,
    AuditEventPage,
    AuditFacets,
    AuditResourceTypeOption,
)
from backend.api.schemas.base import Contract
from backend.api.schemas.bundles import (
    BundleExport,
    BundleExportAccepted,
    BundleExportPreview,
    BundleExportRequest,
    BundleGroup,
    BundleItem,
    BundleItemChoice,
    BundleItemOption,
)
from backend.api.schemas.common import JobAccepted, UserRef
from backend.api.schemas.compute import (
    ComputeBackend,
    GpuSpec,
    Machine,
    MachineHardware,
    MachineUsage,
    MachineUtilizationSeries,
    QueueEntry,
    UtilizationPoint,
)
from backend.api.schemas.invites import Invite, InviteRequest
from backend.api.schemas.sdk import SdkClient, SdkInfo, SdkSnippet
from backend.api.schemas.secrets import Secret, SecretCreate, SecretRotate, SecretUpdate, SecretUseEvent

router = APIRouter()


class Plugin(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "triton-target",
        "name": "triton-target",
        "version": "0.5.0",
        "description": "Deploy models to an NVIDIA Triton inference server.",
        "kinds": ["deployment_target"],
        "source": {"type": "pip", "ref": "mw-triton"},
        "compatible": False,
        "compatibility_message": "needs plugin API ≥ 2",
        "enabled": False,
        "permissions": [{"id": "network", "detail": "Egress to the Triton server URL", "approved": False}],
        "installed_at": "2026-12-10T14:00:00Z",
        "installed_by": {"id": "u_chethan04", "name": "Chethan", "kind": "user"},
    }
    id: str
    name: str
    version: str
    description: str
    kinds: list[Literal["component", "stage", "connector", "metric", "deployment_target"]]
    source: PluginSource
    compatible: bool
    compatibility_message: str | None = Field(None, description="why it is incompatible")
    enabled: bool
    permissions: list[PluginPermission]
    installed_at: datetime
    installed_by: UserRef


class PluginCatalog(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "plugin_api_version": "1.4",
        "kinds": [
            {"id": "component", "label": "Components"},
            {"id": "stage", "label": "Stages"},
            {"id": "connector", "label": "Connectors"},
            {"id": "metric", "label": "Metrics"},
            {"id": "deployment_target", "label": "Deployment targets"},
        ],
        "items": [],
    }
    plugin_api_version: str
    kinds: list[PluginKind]
    items: list[Plugin]


class PluginInstallRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"source": "mw-medical-metrics==0.8.2"}
    source: str = Field(description="package name, wheel URL or git URL; the backend detects the type")


class PluginKind(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "deployment_target", "label": "Deployment targets"}
    id: Literal["component", "stage", "connector", "metric", "deployment_target"]
    label: str = Field(description="tab label")


class PluginPermission(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "network", "detail": "Fetch records from zenodo.org", "approved": True}
    id: Literal["network", "gpu", "secrets"]
    detail: str
    approved: bool


class PluginSource(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"type": "git", "ref": "github.com/example/dicom-loader"}
    type_: Literal["pip", "wheel", "git"] = Field(alias="type")
    ref: str = Field(description="package name, wheel URL or git URL")


class PluginUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"enabled": True, "approve_permissions": ["network"]}
    enabled: bool | None = Field(None)
    approve_permissions: list[str] | None = Field(None, description="permission ids to approve")


AuditActionOption.model_rebuild()
AuditChange.model_rebuild()
AuditEvent.model_rebuild()
AuditEventDetail.model_rebuild()
AuditEventPage.model_rebuild()
AuditFacets.model_rebuild()
AuditResourceTypeOption.model_rebuild()
BundleExport.model_rebuild()
BundleExportAccepted.model_rebuild()
BundleExportPreview.model_rebuild()
BundleExportRequest.model_rebuild()
BundleGroup.model_rebuild()
BundleItem.model_rebuild()
BundleItemChoice.model_rebuild()
BundleItemOption.model_rebuild()
ComputeBackend.model_rebuild()
GpuSpec.model_rebuild()
Invite.model_rebuild()
InviteRequest.model_rebuild()
Machine.model_rebuild()
MachineHardware.model_rebuild()
MachineUsage.model_rebuild()
MachineUtilizationSeries.model_rebuild()
Plugin.model_rebuild()
PluginCatalog.model_rebuild()
PluginInstallRequest.model_rebuild()
PluginKind.model_rebuild()
PluginPermission.model_rebuild()
PluginSource.model_rebuild()
PluginUpdate.model_rebuild()
QueueEntry.model_rebuild()
SdkClient.model_rebuild()
SdkInfo.model_rebuild()
SdkSnippet.model_rebuild()
Secret.model_rebuild()
SecretCreate.model_rebuild()
SecretRotate.model_rebuild()
SecretUpdate.model_rebuild()
SecretUseEvent.model_rebuild()
UtilizationPoint.model_rebuild()


PLUGINS_EXAMPLE: dict[str, Any] = {
    **PluginCatalog.EXAMPLE,
    "items": [
        {
            **Plugin.EXAMPLE,
            "id": "pl_acme00",
            "name": "acme-layers",
            "version": "0.3.1",
            "description": "Gated MLP, RMSNorm v2 and rotary embedding blocks for Model Studio.",
            "kinds": ["component"],
            "source": {"type": "pip", "ref": "acme-layers"},
            "compatible": True,
            "compatibility_message": None,
            "enabled": True,
            "permissions": [],
        },
        {
            **Plugin.EXAMPLE,
            "id": "pl_zeno05",
            "name": "zenodo-connector",
            "version": "1.0.0",
            "description": "Import datasets from Zenodo records by DOI.",
            "kinds": ["connector"],
            "source": {"type": "pip", "ref": "acme-zenodo"},
            "compatible": True,
            "compatibility_message": None,
            "enabled": True,
            "permissions": [{"id": "network", "detail": "Fetch records from zenodo.org", "approved": True}],
        },
        {
            **Plugin.EXAMPLE,
            "id": "pl_medi02",
            "name": "medical-metrics",
            "version": "0.8.2",
            "description": "Quadratic kappa, sensitivity at fixed specificity, AUROC per class.",
            "kinds": ["metric"],
            "source": {"type": "pip", "ref": "mw-medical-metrics"},
            "compatible": True,
            "compatibility_message": None,
            "enabled": True,
            "permissions": [],
        },
        {
            **Plugin.EXAMPLE,
            "id": "pl_dico06",
            "name": "dicom-loader",
            "version": "0.2.0",
            "description": "Read DICOM series into image datasets with windowing.",
            "kinds": ["stage", "connector"],
            "source": {"type": "git", "ref": "github.com/example/dicom-loader"},
            "compatible": True,
            "compatibility_message": None,
            "enabled": False,
            "permissions": [],
        },
        {**Plugin.EXAMPLE, "permissions": []},
    ],
}

planned(
    router,
    "GET",
    "/plugins",
    screen="Plugins",
    summary="Installed plugins, the platform plugin API version and the plugin kinds (the filter tabs).",
    response=PluginCatalog,
    example=PLUGINS_EXAMPLE,
)
planned(
    router,
    "POST",
    "/plugins",
    screen="Plugins",
    summary="'Install from Package…': a package name, wheel URL or git URL.",
    response=JobAccepted,
    request=PluginInstallRequest,
    status_code=202,
)
planned(
    router,
    "PATCH",
    "/plugins/{plugin_id}",
    screen="Plugins",
    summary="Enable or disable a plugin, and approve the permissions its manifest asks for.",
    response=Plugin,
    request=PluginUpdate,
)
