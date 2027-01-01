"""Plugins (d21 "Plugins", d18 §6): list, register a found plugin, enable or disable it and approve permissions.

Plugin code runs in the API process, so these routes take no code and no package names: ``POST
/plugins/available/{name}/install`` installs a plugin that ships with the platform, other packages are installed by the
operator, and ``POST /plugins`` only rescans for them. Writes need the admin role (``auth.action_for``).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status

from backend.api.schemas.plugins import (
    AvailablePlugin,
    Plugin,
    PluginCatalog,
    PluginContents,
    PluginCopyUpdate,
    PluginFailure,
    PluginInstallRequest,
    PluginKind,
    PluginUpdate,
)
from backend.core.features.plugins import get_plugin_registry
from backend.core.features.plugins.installer import InstallStatus, PluginInstaller, PluginInstallError, first_party
from backend.core.features.plugins.manifest import PLUGIN_API_VERSION
from backend.core.features.plugins.registry import PluginNotFoundError, PluginRecord, PluginRegistry, PluginStateError
from backend.core.platform.first_party import FIRST_PARTY, FirstPartyPlugin, is_installed
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity import auth
from backend.core.tenancy.identity.store import Principal

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/plugins", tags=["plugins"])

KIND_LABELS = {
    "component": "Components",
    "stage": "Stages",
    "training_program": "Training programs",
    "training_backend": "Trainers",
    "finetuning": "Fine-tuning",
    "modality": "Data types",
    "optimization": "Optimizations",
    "evaluator": "Evaluators",
    "metric": "Metrics",
    "environment": "Environments",
    "content": "Templates and samples",
    "connector": "Connectors",
    "deployment_target": "Deployment targets",
    "execution_backend": "Execution backends",
    "storage_backend": "Storage backends",
    "data_framework": "Data-pipeline frameworks",
    "data_step": "Data-pipeline steps",
    "processing_engine": "Processing engines",
    "data_verifier": "Data-generation verifiers",
    "scraper": "Scrapers",
    "feature": "Features",
    "generator": "Data generators",
    "compute_provider": "GPU rental",
    "compute_runtime": "Worker runtimes",
    "tracker": "Experiment trackers",
    "serving_runtime": "Model servers",
    "pipeline_component": "Pipeline components",
}
# What a plugin adds is listed by kind, content by what it is.
CONTENTS_LABELS = KIND_LABELS | {
    "finetuning_method": "Fine-tuning methods",
    "finetuning_strategy": "Fine-tuning strategies",
    "pipeline_template": "Pipeline templates",
    "graph_template": "Model templates",
    "sample": "Sample projects",
    "guide": "Guided projects",
}
PLUGINS_OFF = "Plugins are turned off on this server."
_REMOTE = re.compile(r"(://|^git@|\.whl$|\.git$)")


def _contents(names: Mapping[str, Iterable[str]]) -> list[PluginContents]:
    return [PluginContents(label=CONTENTS_LABELS.get(kind, kind), items=list(items)) for kind, items in names.items()]


def _provides(plugin: FirstPartyPlugin | None) -> list[PluginContents]:
    """What a plugin that is not loaded is known to add."""
    return _contents({kind: entries.values() for kind, entries in plugin.provides.items()}) if plugin else []


def _copy_update(registry: PluginRegistry, record: PluginRecord) -> PluginCopyUpdate | None:
    """The update of a plugin installed from the Plugins screen, when its copy is not the platform's own code."""
    folder, installer = registry.own_folder(record), registry.installer
    plugin = first_party(folder.name) if folder is not None else None
    if folder is None or installer is None or plugin is None:
        return None
    now = installer.status(plugin.name)
    if now.state == "installing":
        return PluginCopyUpdate(state="installing", message="", blocked_reason="")
    if not installer.outdated(folder):
        return None
    failed = now.state == "failed"
    return PluginCopyUpdate(
        state="failed" if failed else "idle",
        message=now.message if failed else "",
        blocked_reason=installer.why_not(plugin),
    )


def _view(record: PluginRecord, entry: dict[str, Any], registry: PluginRegistry) -> Plugin:
    approved = set(entry.get("approved", []))
    manifest = record.manifest
    shipped = next((p for p in FIRST_PARTY if is_installed(p, {record.plugin_id})), None)
    return Plugin.model_validate(
        {
            "id": record.plugin_id,
            "name": manifest.name,
            "label": shipped.label if shipped else manifest.name,
            "version": manifest.version,
            "description": manifest.description,
            "kinds": manifest.kinds,
            "source": {"type": record.source_type, "ref": record.source_ref},
            "compatible": record.compatible_message is None,
            "compatibility_message": record.compatible_message,
            "enabled": bool(entry.get("enabled")),
            "status": record.status,
            "error": record.error,
            "requires": manifest.requires,
            "needs": shipped.needs if shipped else "",
            "adds": _contents(record.context.added) if record.context else _provides(shipped),
            "update": _copy_update(registry, record),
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
        items=[_view(r, e, registry) for r, e in registry.records()],
        unreadable=[PluginFailure(**f) for f in registry.failures()],
    )


def _available(plugin: FirstPartyPlugin, registry: PluginRegistry) -> AvailablePlugin:
    installer = registry.installer if registry.enabled else None
    status_now = installer.status(plugin.name) if installer else InstallStatus()
    reason = installer.why_not(plugin) if installer else PLUGINS_OFF
    if is_installed(plugin, _removed_ids(registry)):
        reason = ""  # its files are still on the server: nothing to download
    return AvailablePlugin(
        name=plugin.name,
        label=plugin.label,
        kind=plugin.kind,
        description=plugin.description,
        installed=is_installed(plugin, _installed_ids(registry)),
        needs=plugin.needs,
        adds=_provides(plugin),
        can_install=not reason,
        cannot_install_reason=reason,
        install_state=status_now.state,
        install_message=status_now.message,
        install_command=plugin.install,
        docker_command=plugin.docker,
    )


def _installed_ids(registry: PluginRegistry) -> set[str]:
    return {value for r, _ in registry.records() for value in (r.plugin_id, r.source_ref)}


def _removed_ids(registry: PluginRegistry) -> set[str]:
    return {value for pair in registry.removed().items() for value in pair}


@router.get("/available", response_model=list[AvailablePlugin])
async def list_available_plugins() -> list[AvailablePlugin]:
    """The plugins that ship with the platform: whether each is installed, can be from here, or is being."""
    registry = get_plugin_registry()
    return [_available(p, registry) for p in FIRST_PARTY]


def _install(registry: PluginRegistry, installer: PluginInstaller, plugin: FirstPartyPlugin, actor: dict[str, str]) -> None:
    """Install, then load it when it asks for no permissions (those an admin approves first)."""
    try:
        if not is_installed(plugin, _removed_ids(registry)):
            installer.install(plugin)
        registry.restore(f"modelwright-{plugin.name}")
        registry.discover(actor)
        record = next((r for r, _ in registry.records() if is_installed(plugin, {r.plugin_id})), None)
        if record is None:
            raise PluginInstallError("It was installed, but the platform cannot read it; see the server's log.")
        if not record.manifest.permissions:
            registry.update(record.plugin_id, True, None)
        if record.status == "failed":
            raise PluginInstallError(f"It was installed, but does not start: {record.error}")
    except (PluginInstallError, PluginStateError) as exc:
        installer.finish(plugin, str(exc))
    except Exception as exc:  # a background task: the screen shows it, nothing else would
        logger.exception("Installing the plugin %s failed", plugin.name)
        installer.finish(plugin, f"{type(exc).__name__}: {exc}")
    else:
        installer.finish(plugin)


@router.post("/available/{name}/install", response_model=AvailablePlugin, status_code=status.HTTP_202_ACCEPTED)
async def install_available_plugin(
    name: str,
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(auth.current_principal),
) -> AvailablePlugin:
    """Start installing a plugin that ships with the platform; ``GET /plugins/available`` tells how it goes."""
    auth.require(principal, "admin")
    registry = get_plugin_registry()
    installer, plugin = registry.installer, first_party(name)
    if plugin is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No plugin {name!r} ships with the platform; there are {', '.join(p.name for p in FIRST_PARTY)}.",
        )
    if is_installed(plugin, _installed_ids(registry)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"{plugin.label} is installed already.")
    if installer is None or not registry.enabled:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=PLUGINS_OFF)
    try:
        installer.begin(plugin, on_server=is_installed(plugin, _removed_ids(registry)))
    except PluginInstallError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    annotate(request, resource_id=f"modelwright-{plugin.name}", resource_label=plugin.label)
    actor = {"id": principal.user_id or principal.subject, "name": principal.name, "kind": "user"}
    background.add_task(_install, registry, installer, plugin, actor)  # a plain function: runs on a worker thread
    return _available(plugin, registry)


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
            detail="The platform only installs the plugins that ship with it (plugin code runs in the API process). Install "
            "this package yourself (uv add <package>), restart or rescan, then give its name here.",
        )
    registry = get_plugin_registry()
    actor = {"id": principal.user_id or principal.subject, "name": principal.name, "kind": "user"}
    await asyncio.to_thread(registry.restore, source)
    await asyncio.to_thread(registry.discover, actor)
    match = next(((r, e) for r, e in registry.records() if source in (r.plugin_id, r.source_ref)), None)
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No plugin matches {source!r}. It needs the modelwright.plugins entry point (installed package) "
            "or a folder under RUNTIME_PATH/plugins with plugin.json (and PLUGINS_ALLOW_DIRECTORY=true).",
        )
    annotate(request, resource_id=match[0].plugin_id, resource_label=match[0].plugin_id)
    return _view(*match, registry)


@router.patch("/{plugin_id}", response_model=Plugin, response_model_by_alias=True)
async def update_plugin(
    plugin_id: str,
    body: PluginUpdate,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
) -> Plugin:
    """Enable or disable a plugin and approve the permissions its manifest asks for."""
    auth.require(principal, "admin")
    changed = [] if body.enabled is None else ["enabled" if body.enabled else "disabled"]
    changed += [f"approved {p}" for p in body.approve_permissions or []]
    annotate(request, resource_id=plugin_id, resource_label=plugin_id, summary=", ".join(changed))
    registry = get_plugin_registry()
    try:
        record, entry = await asyncio.to_thread(registry.update, plugin_id, body.enabled, body.approve_permissions)
    except PluginNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PluginStateError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return _view(record, entry, registry)


def _update_copy(registry: PluginRegistry, installer: PluginInstaller, plugin: FirstPartyPlugin, folder: Path) -> None:
    try:
        installer.install(plugin)
        registry.reload(folder)
    except PluginInstallError as exc:
        installer.finish(plugin, str(exc))
    except Exception as exc:  # a background task: the screen shows it, nothing else would
        logger.exception("Updating the plugin %s failed", plugin.name)
        installer.finish(plugin, f"{type(exc).__name__}: {exc}")
    else:
        installer.finish(plugin)


@router.post(
    "/{plugin_id}/update",
    response_model=Plugin,
    response_model_by_alias=True,
    status_code=status.HTTP_202_ACCEPTED,
)
async def update_plugin_copy(
    plugin_id: str,
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(auth.current_principal),
) -> Plugin:
    """Start replacing the copy of a plugin installed from the Plugins screen with the platform's own code. The old copy
    runs until the new one is there and stays when that fails; ``GET /plugins`` tells how it goes (``update``)."""
    auth.require(principal, "admin")
    registry = get_plugin_registry()
    try:
        record = registry.get(plugin_id)
    except PluginNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    folder, installer = registry.own_folder(record), registry.installer
    plugin = first_party(folder.name) if folder is not None else None
    if folder is None or installer is None or plugin is None:
        detail = f"{plugin_id} is part of the server's installation: it is updated with the server."
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)
    if not installer.outdated(folder):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"{plugin.label} is up to date.")
    try:
        installer.begin(plugin)
    except PluginInstallError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    annotate(request, resource_id=plugin_id, resource_label=plugin_id, summary="updated")
    background.add_task(_update_copy, registry, installer, plugin, folder)
    entry = next(e for r, e in registry.records() if r is record)
    return _view(record, entry, registry)


@router.delete("/{plugin_id}", status_code=status.HTTP_204_NO_CONTENT)
async def uninstall_plugin(
    plugin_id: str,
    request: Request,
    principal: Principal = Depends(auth.current_principal),
) -> None:
    """Uninstall a plugin: it is unloaded and leaves the list. One installed from the Plugins screen is deleted; one that
    is part of the server's image stays there unused, and installing it again takes no download. What it made is kept."""
    auth.require(principal, "admin")
    annotate(request, resource_id=plugin_id, resource_label=plugin_id)
    registry = get_plugin_registry()
    try:
        await asyncio.to_thread(registry.uninstall, plugin_id)
    except PluginNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PluginStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
