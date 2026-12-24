"""Request and response models of the plugin routes (contracts from docs/design/d21, behaviour in d18 §6)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.common import UserRef

PluginKindId = Literal["component", "stage", "connector", "metric", "deployment_target", "data_framework", "data_step", "processing_engine", "data_verifier"]


class PluginKind(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "deployment_target", "label": "Deployment targets"}
    id: PluginKindId
    label: str = Field(description="tab label")


class PluginPermission(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"id": "network", "detail": "Fetch records from zenodo.org", "approved": True}
    id: Literal["network", "gpu", "secrets"]
    detail: str
    approved: bool


class PluginSource(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"type": "pip", "ref": "acme-layers"}
    type_: Literal["pip", "directory"] = Field(
        alias="type",
        description="pip: an installed package with the modelwright.plugins entry point; directory: a "
        "folder under RUNTIME_PATH/plugins",
    )
    ref: str = Field(description="distribution name, or folder name")


class Plugin(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "acme-layers",
        "name": "acme-layers",
        "version": "0.3.1",
        "description": "Gated MLP and rotary embedding blocks for Model Studio.",
        "kinds": ["component"],
        "source": {"type": "pip", "ref": "acme-layers"},
        "compatible": True,
        "compatibility_message": None,
        "enabled": True,
        "status": "loaded",
        "error": None,
        "permissions": [],
        "installed_at": "2026-12-10T14:00:00Z",
        "installed_by": {"id": "system", "name": "Platform", "kind": "system"},
    }
    id: str
    name: str
    version: str
    description: str
    kinds: list[PluginKindId]
    source: PluginSource
    compatible: bool
    compatibility_message: str | None = Field(None, description="why it is incompatible")
    enabled: bool = Field(description="the admin's choice; a plugin that failed to load stays enabled=true")
    status: Literal["loaded", "disabled", "failed", "incompatible"] = Field(description="what the platform did with it")
    error: str | None = Field(None, description="why it failed to load")
    permissions: list[PluginPermission]
    installed_at: datetime
    installed_by: UserRef


class PluginFailure(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"name": "broken", "ref": "broken-pkg", "error": "ImportError: no module"}
    name: str
    ref: str
    error: str = Field(description="why no manifest could be read from it")


class PluginCatalog(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "plugin_api_version": "1.0",
        "kinds": [
            {"id": "component", "label": "Components"},
            {"id": "stage", "label": "Stages"},
            {"id": "connector", "label": "Connectors"},
            {"id": "metric", "label": "Metrics"},
            {"id": "deployment_target", "label": "Deployment targets"},
            {"id": "data_framework", "label": "Data-pipeline frameworks"},
            {"id": "data_step", "label": "Data-pipeline steps"},
            {"id": "processing_engine", "label": "Processing engines"},
            {"id": "data_verifier", "label": "Data-generation verifiers"},
        ],
        "items": [Plugin.EXAMPLE],
        "unreadable": [],
    }
    plugin_api_version: str
    kinds: list[PluginKind]
    items: list[Plugin]
    unreadable: list[PluginFailure] = Field(
        description="plugins found but not describable (bad manifest, import error)"
    )


class PluginInstallRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"source": "acme-layers"}
    source: str = Field(
        min_length=1,
        max_length=200,
        description="plugin id, installed distribution name or plugins folder name. The platform rescans and returns "
        "the matching plugin. It does not download packages: install them with `uv add` (d17 §10)",
    )


class PluginUpdate(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"enabled": True, "approve_permissions": ["network"]}
    enabled: bool | None = Field(None)
    approve_permissions: list[str] | None = Field(None, description="permission ids to approve")


class AvailablePlugin(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "name": "example",
        "label": "Example plugin",
        "kind": "data_step",
        "description": "What the plugin adds.",
        "installed": False,
        "install_command": "cd backend && uv sync --extra cpu --extra plugin-example",
        "docker_command": 'docker build --build-arg PLUGINS="example" --build-context plugins=plugins -t <image> backend',
    }
    name: str = Field(description="the plugin's short name (the PLUGINS build argument)")
    label: str
    kind: str = Field(description="a kind of GET /plugins")
    description: str
    installed: bool = Field(description="a registered plugin matches it")
    install_command: str = Field(description="installs it into a local backend environment")
    docker_command: str = Field(description="builds an image that includes it")
