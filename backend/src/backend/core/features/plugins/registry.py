"""The plugin registry: discovers plugins, keeps their enabled state, loads and unloads them with failure isolation.

Sources: Python packages that declare the ``modelwright.plugins`` entry point (a module with ``register(context)``
and its manifest in a ``plugin.json`` beside it, read without importing the module, so a disabled plugin's code never
runs; an older package with ``MANIFEST`` in the module is imported to read it), and folders under ``RUNTIME_PATH/plugins/<name>/`` with a ``plugin.json`` manifest and a Python
file (only when ``PLUGINS_ALLOW_DIRECTORY`` is on). A plugin that fails to import, has a bad manifest or raises in
``register`` is recorded as failed with its error and rolled back; it never stops the platform or other plugins.
Plugin code runs in the API process, so the API cannot upload code: an operator installs packages (``uv add``), and
``installer.py`` those that ship with the platform.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.machinery import PathFinder
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from pydantic import ValidationError

from backend.core.features.plugins.context import PluginContext, PluginError
from backend.core.features.plugins.installer import PluginInstaller
from backend.core.features.plugins.manifest import (
    ENTRY_POINT_GROUP,
    MANIFEST_FILE,
    PluginManifest,
    compatibility,
)

logger = logging.getLogger(__name__)

PluginStatus = Literal["loaded", "disabled", "failed", "incompatible"]
SourceType = Literal["pip", "directory"]
STATE_FILE = "state.json"
MAX_ERROR_CHARS = 500
SYSTEM_ACTOR = {"id": "system", "name": "Platform", "kind": "system"}


class PluginNotFoundError(LookupError):
    """No discovered plugin has this id."""


class PluginStateError(ValueError):
    """A plugin cannot go into the requested state (incompatible, unapproved permissions, unknown permission)."""


@dataclass
class PluginRecord:
    """One discovered plugin: what it declares, where it came from, and its runtime state."""

    manifest: PluginManifest
    source_type: SourceType
    source_ref: str
    compatible_message: str | None
    module: ModuleType | None = None
    folder: Path | None = None
    entry_point: EntryPoint | None = field(default=None, repr=False)  # loaded when the plugin is enabled
    status: PluginStatus = "disabled"
    error: str | None = None
    context: PluginContext | None = field(default=None, repr=False)

    @property
    def plugin_id(self) -> str:
        return self.manifest.name


class PluginRegistry:
    """Thread-safe registry; ``entry_point_source`` is injectable for tests."""

    def __init__(
        self,
        plugins_dir: Path,
        *,
        allow_directory: bool = False,
        enabled: bool = True,
        entry_point_source: Callable[[], Iterable[EntryPoint]] | None = None,
        installer: PluginInstaller | None = None,
    ) -> None:
        self.plugins_dir = plugins_dir
        self.allow_directory = allow_directory
        self.enabled = enabled
        self._entry_points = entry_point_source or (lambda: entry_points(group=ENTRY_POINT_GROUP))
        self.installer = installer
        self._records: dict[str, PluginRecord] = {}
        self._removed: dict[str, str] = {}  # uninstalled, but its package is still on the server: id -> source_ref
        self._failures: list[dict[str, str]] = []  # plugins that could not even be described (no usable manifest)
        self._lock = threading.RLock()
        self.started = False  # startup ran in this process

    # ---- state file ------------------------------------------------------------------------------------------

    def _state(self) -> dict[str, dict[str, Any]]:
        path = self.plugins_dir / STATE_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Plugin state %s is unreadable, treating every plugin as new: %s", path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def _save_state(self, state: dict[str, dict[str, Any]]) -> None:
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        temp = self.plugins_dir / f"{STATE_FILE}.tmp"
        temp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(self.plugins_dir / STATE_FILE)

    def _entry(
        self, record: PluginRecord, state: dict[str, dict[str, Any]], actor: dict[str, str] | None
    ) -> dict[str, Any]:
        """The record's persisted entry, created on first sight: entry-point plugins that ask for nothing start
        enabled (the operator installed them), everything else starts disabled."""
        entry = state.get(record.plugin_id)
        if entry is None:
            entry = {
                "enabled": record.source_type == "pip" and not record.manifest.permissions,
                "approved": [],
                "installed_at": datetime.now(UTC).isoformat(),
                "installed_by": actor or SYSTEM_ACTOR,
            }
            state[record.plugin_id] = entry
        return entry

    # ---- discovery -------------------------------------------------------------------------------------------

    def discover(self, actor: dict[str, str] | None = None, *, persist: bool = True) -> dict[str, dict[str, Any]]:
        """Find plugins and describe them; already known plugins keep their loaded state. Returns the state with an
        entry for each new plugin, written to the state file unless ``persist`` is off. Never raises."""
        with self._lock:
            found: list[PluginRecord] = []
            self._failures = []
            if self.enabled:
                if self.installer is not None:
                    self.installer.use_installed()
                found.extend(self._discover_entry_points())
                if self.allow_directory:
                    found.extend(self._discover_folders())
            state = self._state()
            self._removed = {}
            for record in found:
                if state.get(record.plugin_id, {}).get("removed"):
                    self._removed[record.plugin_id] = record.source_ref
                    continue
                if record.plugin_id in self._records:
                    continue
                self._records[record.plugin_id] = record
                self._entry(record, state, actor)
            if persist:
                try:
                    self._save_state(state)
                except OSError as exc:
                    logger.error("Could not save the plugin state: %s", exc)
            return state

    def _discover_entry_points(self) -> list[PluginRecord]:
        records: list[PluginRecord] = []
        try:
            points = list(self._entry_points())
        except Exception:
            logger.exception("Could not list the %s entry points", ENTRY_POINT_GROUP)
            return records
        for point in points:
            ref = point.dist.name if point.dist is not None else point.name
            module: ModuleType | None = None
            try:
                shipped = _shipped_manifest(point.module)
                if shipped is not None:  # read without importing: a disabled plugin's code never runs
                    manifest = PluginManifest.model_validate_json(shipped.read_text(encoding="utf-8"))
                else:  # an older package with MANIFEST in its module: importing it is the only way to read it
                    module = _load_entry_point(point)
                    manifest = PluginManifest.model_validate(getattr(module, "MANIFEST", None))
            except Exception as exc:
                logger.exception("Plugin entry point %s failed to load", point.name)
                self._failures.append({"name": point.name, "ref": ref, "error": _short(exc)})
                continue
            record = PluginRecord(manifest, "pip", ref, compatibility(manifest), module=module, entry_point=point)
            if record.compatible_message:
                record.status = "incompatible"
            records.append(record)
        return records

    def _discover_folders(self) -> list[PluginRecord]:
        records: list[PluginRecord] = []
        if not self.plugins_dir.is_dir():
            return records
        for folder in sorted(p for p in self.plugins_dir.iterdir() if p.is_dir()):
            try:
                manifest = PluginManifest.model_validate_json((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
                if manifest.name != folder.name:
                    raise PluginError(f"the folder is named {folder.name!r} but the manifest name is {manifest.name!r}")
            except (OSError, ValidationError, PluginError) as exc:
                logger.error("Plugin folder %s has no valid %s: %s", folder, MANIFEST_FILE, exc)
                self._failures.append({"name": folder.name, "ref": folder.name, "error": _short(exc)})
                continue
            record = PluginRecord(manifest, "directory", folder.name, compatibility(manifest), folder=folder)
            if record.compatible_message:
                record.status = "incompatible"
            records.append(record)
        return records

    # ---- loading ---------------------------------------------------------------------------------------------

    def startup(self, *, persist: bool = True) -> None:
        """Discover plugins and load the enabled ones. Never raises.

        ``persist`` off (a process other than the API: a preview, a pipeline worker) reads the state file but never
        writes it, so processes do not race on it; a plugin it has no entry for gets the default (enabled when it is
        an installed package that asks for no permissions).
        """
        self.started = True
        try:
            state = self.discover(persist=persist)
            with self._lock:
                for record in self._records.values():
                    if _wanted(record, state):
                        self._load(record, state)
        except Exception:
            logger.exception("Plugin startup failed; continuing without plugins")

    def _load(self, record: PluginRecord, state: dict[str, dict[str, Any]], asked_by: tuple[str, ...] = ()) -> None:
        """Load the plugins ``record`` requires, then ``record``; without one of them it is failed, with the reason."""
        if record.status == "loaded" or record.compatible_message:
            return
        for name in record.manifest.requires:
            needed = self._records.get(name)
            if needed is not None and name not in asked_by and _wanted(needed, state):
                self._load(needed, state, (*asked_by, record.plugin_id))
        missing = self._missing(record)
        if missing:
            record.status, record.error = "failed", f"It needs {', '.join(missing)}: install or enable that first."
            return
        self._activate(record)

    def _missing(self, record: PluginRecord) -> list[str]:
        """The plugins ``record`` requires that are not loaded."""
        return [n for n in record.manifest.requires if n not in self._records or self._records[n].status != "loaded"]

    def _users(self, plugin_id: str) -> list[PluginRecord]:
        """The other plugins that require this one."""
        return [r for r in self._records.values() if plugin_id in r.manifest.requires]

    def _activate(self, record: PluginRecord) -> None:
        if record.status == "loaded" or record.compatible_message:
            return
        context = PluginContext(record.plugin_id, record.manifest.kinds)
        try:
            if record.module is not None:
                module = record.module
            elif record.entry_point is not None:
                module = _load_entry_point(record.entry_point)
            else:
                module = self._import_folder(record)
            module.register(context)
        except Exception as exc:
            logger.exception("Plugin %s failed to register", record.plugin_id)
            context.rollback()
            record.status, record.error, record.context = "failed", _short(exc), None
            if record.folder is not None:
                record.module = None
                sys.modules.pop(_module_name(record), None)
            return
        record.module, record.context, record.status, record.error = module, context, "loaded", None
        logger.info("Plugin %s %s loaded", record.plugin_id, record.manifest.version)

    def _import_folder(self, record: PluginRecord) -> ModuleType:
        if record.folder is None:
            raise PluginError("not a folder plugin")
        file = (record.folder / record.manifest.entry).resolve()
        if record.folder.resolve() not in file.parents or not file.is_file():
            raise PluginError(f"entry {record.manifest.entry!r} is not a file inside the plugin folder")
        spec = importlib.util.spec_from_file_location(_module_name(record), file)
        if spec is None or spec.loader is None:
            raise PluginError(f"cannot import {file.name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if not callable(getattr(module, "register", None)):
            raise PluginError(f"{record.manifest.entry} has no register(context) function")
        return module

    def _deactivate(self, record: PluginRecord) -> None:
        if record.context is not None:
            record.context.rollback()
        record.context = None
        if record.folder is not None:
            record.module = None
            sys.modules.pop(_module_name(record), None)
        record.status, record.error = "disabled", None

    # ---- queries and changes ---------------------------------------------------------------------------------

    def get(self, plugin_id: str) -> PluginRecord:
        with self._lock:
            if plugin_id not in self._records:
                raise PluginNotFoundError(f"No plugin {plugin_id!r}; see GET /plugins")
            return self._records[plugin_id]

    def records(self) -> list[tuple[PluginRecord, dict[str, Any]]]:
        """Every plugin with its persisted entry, ordered by id."""
        with self._lock:
            state = self._state()
            return [(r, state.get(r.plugin_id, {})) for _, r in sorted(self._records.items())]

    def failures(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._failures)

    def update(
        self, plugin_id: str, enabled: bool | None, approve: list[str] | None
    ) -> tuple[PluginRecord, dict[str, Any]]:
        """Approve permissions and/or enable or disable a plugin. Enabling loads it; the result may be ``failed``."""
        with self._lock:
            record = self.get(plugin_id)
            state = self._state()
            entry = self._entry(record, state, None)
            asked = {p.id for p in record.manifest.permissions}
            unknown = sorted(set(approve or []) - asked)
            if unknown:
                raise PluginStateError(f"{plugin_id} does not ask for the permission(s): {', '.join(unknown)}")
            entry["approved"] = sorted(set(entry["approved"]) | set(approve or []))
            if enabled and record.compatible_message:
                raise PluginStateError(f"{plugin_id} is incompatible: {record.compatible_message}")
            if enabled and not _approved(record, entry):
                missing = sorted(asked - set(entry["approved"]))
                raise PluginStateError(f"Approve the permission(s) of {plugin_id} first: {', '.join(missing)}")
            in_use = sorted(r.plugin_id for r in self._users(plugin_id) if r.status == "loaded")
            if enabled is False and in_use:
                users = " and ".join(in_use)
                raise PluginStateError(f"{users} cannot run without {plugin_id}; disable {users} first")
            unmet = [n for n in record.manifest.requires if n not in self._records or not _wanted(self._records[n], state)]
            if enabled and unmet:
                raise PluginStateError(f"{plugin_id} needs {', '.join(unmet)}; install or enable that first")
            if enabled is not None:
                entry["enabled"] = enabled
            self._save_state(state)
            if enabled is True:
                self._load(record, state)
                for user in self._users(plugin_id):  # enabled earlier, but failed without this one
                    if _wanted(user, state):
                        self._load(user, state)
            elif enabled is False and record.status in ("loaded", "failed"):
                self._deactivate(record)
            return record, entry


    def removed(self) -> dict[str, str]:
        """The uninstalled plugins whose package is still on the server (id -> source_ref)."""
        with self._lock:
            return dict(self._removed)

    def restore(self, name: str) -> None:
        """Forget that the plugin with this id or source_ref was uninstalled: the next ``discover`` finds it again."""
        with self._lock:
            state = self._state()
            ids = {i for i, ref in self._removed.items() if name in (i, ref)} | {name}
            kept = {i: entry for i, entry in state.items() if not (i in ids and entry.get("removed"))}
            if len(kept) < len(state):
                self._save_state(kept)

    def own_folder(self, record: PluginRecord) -> Path | None:
        """The folder of a plugin installed from the Plugins screen; None for any other."""
        location = _location(record)
        if self.installer is None or location is None:
            return None
        return self.installer.folder_of(record.plugin_id, location)

    def reload(self, folder: Path, *, persist: bool = True) -> None:
        """Run the new code of a folder whose files were replaced: the plugins in it, and those that require one of
        them, are unloaded, described again and loaded when they are switched on. Their switches and approvals stay."""
        with self._lock:
            again = [r for r in self._records.values() if _location(r) == folder.resolve()]
            for record in again:  # grows while it runs: the users of a user too
                again.extend(u for u in self._users(record.plugin_id) if u not in again)
            for record in again:
                self._deactivate(record)
                del self._records[record.plugin_id]
                _forget_code(record)
            importlib.invalidate_caches()
            state = self.discover(persist=persist)
            for record in [self._records[r.plugin_id] for r in again if r.plugin_id in self._records]:
                if _wanted(record, state):
                    self._load(record, state)

    def uninstall(self, plugin_id: str) -> PluginRecord:
        """Take a plugin off the platform. The folder of one installed from the Plugins screen is deleted; the files of
        any other (part of the server's image or environment) are the operator's, so it is only marked as removed.
        Either way it is unloaded, no process loads it again, and its approvals are forgotten."""
        with self._lock:
            record = self.get(plugin_id)
            in_use = sorted(r.plugin_id for r in self._users(plugin_id) if r.status == "loaded")
            if in_use:
                users = " and ".join(in_use)
                raise PluginStateError(f"{users} cannot run without {plugin_id}; uninstall or disable {users} first")
            location, folder = _location(record), self.own_folder(record)
            # Its folder also holds copies of the plugins it requires: those run from another copy, or go too.
            carried = [r for r in self._records.values() if folder and r is not record and _location(r) == location]
            if self.installer is not None and folder is not None:
                try:
                    self.installer.uninstall(folder)
                except OSError as exc:
                    raise PluginStateError(f"The files of {plugin_id} could not be deleted: {exc}") from exc
            for gone in (record, *carried):
                self._deactivate(gone)
                del self._records[gone.plugin_id]
            state = self._state()
            state[plugin_id] = {"enabled": False, "approved": [], "removed": True}
            self._save_state(state)
            state = self.discover()  # is another copy of it still on the server?
            for again in [self._records[r.plugin_id] for r in carried if r.plugin_id in self._records]:
                if _wanted(again, state):
                    self._load(again, state)
            if plugin_id not in self._removed:
                self.restore(plugin_id)
            logger.info("Plugin %s uninstalled", plugin_id)
            return record


def _forget_code(record: PluginRecord) -> None:
    """Drop an installed package's plugin from the imported modules, so that loading it reads its files again."""
    if record.entry_point is None:
        return
    package = record.entry_point.module.split(".")[0]
    for name in [n for n in sys.modules if n == package or n.startswith(f"{package}.")]:
        del sys.modules[name]


def _shipped_manifest(module_path: str) -> Path | None:
    """The ``plugin.json`` next to an entry point's module, found without importing anything (``PathFinder`` only
    searches the path), or None when the package does not ship one."""
    parts = module_path.split(".")
    search: list[str] | None = None
    spec = None
    for part in parts:
        spec = PathFinder.find_spec(part, search)
        if spec is None:
            return None
        search = list(spec.submodule_search_locations or [])
    if spec is None or not spec.origin:
        return None
    candidate = Path(spec.origin).parent / MANIFEST_FILE
    return candidate if candidate.is_file() else None


def _load_entry_point(point: EntryPoint) -> ModuleType:
    module = point.load()
    if not isinstance(module, ModuleType):
        raise PluginError(f"the entry point {point.value!r} names an object, not a module")
    if not callable(getattr(module, "register", None)):
        raise PluginError("the entry point module has no register(context) function")
    return module


def _location(record: PluginRecord) -> Path | None:
    """The folder of an installed package's plugin (site-packages, or its own under plugin_packages)."""
    dist = record.entry_point.dist if record.entry_point is not None else None
    return Path(str(dist.locate_file(""))).resolve() if dist is not None else None


def _wanted(record: PluginRecord, state: dict[str, dict[str, Any]]) -> bool:
    """Whether an admin (or the default) has this plugin switched on, with everything it asks for approved."""
    entry = state.get(record.plugin_id, {})
    return bool(entry.get("enabled")) and _approved(record, entry)


def _approved(record: PluginRecord, entry: dict[str, Any]) -> bool:
    return {p.id for p in record.manifest.permissions} <= set(entry.get("approved", []))


def _module_name(record: PluginRecord) -> str:
    return f"modelwright_plugin_{record.plugin_id.replace('-', '_')}"


def _short(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 3] + "..."
