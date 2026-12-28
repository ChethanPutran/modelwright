"""Plugins (d21 "Plugins", d18 §6): list, register a found plugin, enable or disable it and approve permissions.

Plugin code runs in the API process, so these routes never install or upload code: packages are installed by the
operator, and ``POST /plugins`` only rescans for them. Writes need the admin role (``auth.action_for``).
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.api.schemas.plugins import (
    AvailablePlugin,
    Plugin,
    PluginCatalog,
    PluginFailure,
    PluginInstallRequest,
    PluginKind,
    PluginUpdate,
)
from backend.core.features.plugins import get_plugin_registry
from backend.core.features.plugins.first_party import FIRST_PARTY, is_installed
from backend.core.features.plugins.manifest import PLUGIN_API_VERSION
from backend.core.features.plugins.registry import PluginNotFoundError, PluginRecord, PluginStateError
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal

router = APIRouter(prefix="/plugins", tags=["plugins"])

KIND_LABELS = {
    "component": "Components",
    "stage": "Stages",
    "connector": "Connectors",
    "metric": "Metrics",
    "deployment_target": "Deployment targets",
    "data_framework": "Data-pipeline frameworks",
    "data_step": "Data-pipeline steps",
    "processing_engine": "Processing engines",
    "data_verifier": "Data-generation verifiers",
    # Plugin API 2.0 (D27 §5)
    "modality": "Data types",
    "training_program": "Training programs",
    "optimization": "Optimizations",
    "execution_backend": "Execution backends",
    "storage_backend": "Artifact stores",
    "environment": "Environments",
    "evaluator": "Evaluators",
    "content": "Templates and guided projects",
}
_REMOTE = re.compile(r"(://|^git@|\.whl$|\.git$)")


def _view(record: PluginRecord, entry: dict[str, Any]) -> Plugin:
    approved = set(entry.get("approved", []))
    manifest = record.manifest
    return Plugin.model_validate(
        {
            "id": record.plugin_id,
            "name": manifest.name,
            "version": manifest.version,
            "description": manifest.description,
            "kinds": manifest.kinds,
            "source": {"type": record.source_type, "ref": record.source_ref},
            "compatible": record.compatible_message is None,
            "compatibility_message": record.compatible_message,
            "enabled": bool(entry.get("enabled")),
            "status": record.status,
            "error": record.error,
            "permissions": [
                {"id": p.id, "detail": p.detail, "approved": p.id in approved} for p in manifest.permissions
            ],
            "installed_at": entry.get("installed_at") or datetime.now().astimezone().isoformat(),
            "installed_by": entry.get("installed_by") or {"id": "system", "name": "Platform", "kind": "system"},
        }
    )


@router.get("", response_model=PluginCatalog, response_model_by_alias=True)
async def list_plugins() -> PluginCatalog:
    """Installed plugins, the plugin API version, the kinds (filter tabs) and plugins that could not be read."""
    registry = get_plugin_registry()
    return PluginCatalog(
        plugin_api_version=PLUGIN_API_VERSION,
        kinds=[PluginKind.model_validate({"id": k, "label": label}) for k, label in KIND_LABELS.items()],
        items=[_view(r, e) for r, e in registry.records()],
        unreadable=[PluginFailure(**f) for f in registry.failures()],
    )


@router.get("/available", response_model=list[AvailablePlugin])
async def list_available_plugins() -> list[AvailablePlugin]:
    """The first-party plugins in the repository's plugins/ folder, whether each is installed, and how to install it."""
    registry = get_plugin_registry()
    installed = {value for r, _ in registry.records() for value in (r.plugin_id, r.source_ref)}
    return [
        AvailablePlugin(
            name=p.name,
            label=p.label,
            kind=p.kind,
            description=p.description,
            installed=is_installed(p, installed),
            install_command=p.install,
            docker_command=p.docker,
        )
        for p in FIRST_PARTY
    ]


@router.post("", response_model=Plugin, response_model_by_alias=True, status_code=status.HTTP_201_CREATED)
async def register_plugin(
    body: PluginInstallRequest,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
) -> Plugin:
    """Rescan for plugins and return the one named by ``source``. Packages are installed by the operator."""
    auth.require(principal, "admin")
    source = body.source.strip()
    if _REMOTE.search(source):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The platform does not download plugins (plugin code runs in the API process). Install the "
            "package yourself (uv add <package>), restart or rescan, then give its name here.",
        )
    registry = get_plugin_registry()
    actor = {"id": principal.user_id or principal.subject, "name": principal.name, "kind": "user"}
    await asyncio.to_thread(registry.discover, actor)
    match = next(((r, e) for r, e in registry.records() if source in (r.plugin_id, r.source_ref)), None)
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No plugin matches {source!r}. It needs the modelwright.plugins entry point (installed package) "
            "or a folder under RUNTIME_PATH/plugins with plugin.json (and PLUGINS_ALLOW_DIRECTORY=true).",
        )
    annotate(request, resource_id=match[0].plugin_id, resource_label=match[0].plugin_id)
    return _view(*match)


@router.patch("/{plugin_id}", response_model=Plugin, response_model_by_alias=True)
async def update_plugin(
    plugin_id: str,
    body: PluginUpdate,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
) -> Plugin:
    """Enable or disable a plugin and approve the permissions its manifest asks for."""
    auth.require(principal, "admin")
    annotate(request, resource_id=plugin_id, resource_label=plugin_id)
    registry = get_plugin_registry()
    try:
        record, entry = await asyncio.to_thread(registry.update, plugin_id, body.enabled, body.approve_permissions)
    except PluginNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PluginStateError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return _view(record, entry)
