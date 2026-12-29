"""Installs the plugins that ship with the platform, when an admin asks for one on the Plugins screen.

Plugin code runs in the API process, so only the first-party plugins can be installed this way: a request names one of
``FIRST_PARTY``, never a package, a file or an address. Its code comes from the platform's own ``plugins/`` folder;
the packages it needs come from the package index at the versions of the platform's lock file.

A plugin goes to its own folder, ``RUNTIME_PATH/plugin_packages/<name>``, not into the platform's environment: it
survives a new container, the workers that share the runtime folder find it, and since those folders are searched
last, nothing in them replaces a package of the platform. ``PLUGINS_INSTALL`` turns all of this off.
"""

from __future__ import annotations

import importlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import backend
from backend.core.platform.first_party import FIRST_PARTY, FirstPartyPlugin

logger = logging.getLogger(__name__)

PROJECT = Path(backend.__file__).resolve().parents[2]  # the folder of pyproject.toml and uv.lock
SOURCES = PROJECT.parent / "plugins"
INSTALL_TIMEOUT_SECONDS = 1200  # PySpark alone is several hundred megabytes
MAX_MESSAGE_CHARS = 600
InstallState = Literal["idle", "installing", "installed", "failed"]


class PluginInstallError(RuntimeError):
    """The plugin could not be installed; the message says why."""


@dataclass(frozen=True)
class InstallStatus:
    state: InstallState = "idle"
    message: str = ""


def first_party(name: str) -> FirstPartyPlugin | None:
    return next((p for p in FIRST_PARTY if p.name == name), None)


def _inode(folder: Path) -> int:
    try:
        return folder.stat().st_ino
    except OSError:  # taken away this moment
        return 0


def _code(package: Path) -> dict[str, bytes]:
    """A package's files by path, without what Python writes beside them."""
    return {
        str(f.relative_to(package)): f.read_bytes()
        for f in package.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts
    }


class PluginInstaller:
    """One per process; ``run`` is injectable for tests."""

    def __init__(
        self, packages: Path, *, enabled: bool = True, sources: Path = SOURCES, project: Path = PROJECT
    ) -> None:
        self.packages, self.enabled, self.sources, self.project = packages, enabled, sources, project
        self._status: dict[str, InstallStatus] = {}
        self._used: dict[Path, int] = {}  # the folders this process imports from, by inode: an update makes a new one
        self._lock = threading.Lock()

    # ---- what is there ---------------------------------------------------------------------------------------

    def folders(self) -> list[Path]:
        """The folders of installed plugins; only first-party names count, whatever else lies there."""
        if not self.enabled:
            return []
        return [folder for p in FIRST_PARTY if (folder := self.packages / p.name).is_dir()]

    def use_installed(self) -> bool:
        """Make the installed plugins importable here and in Python processes started from here (Spark's workers).
        True when there was a new one."""
        for folder in self.folders():
            self._used.setdefault(folder, _inode(folder))
        new = [str(f) for f in self.folders() if str(f) not in sys.path]
        if not new:
            return False
        sys.path.extend(new)  # last, so the platform's own packages win
        os.environ["PYTHONPATH"] = os.pathsep.join([p for p in (os.environ.get("PYTHONPATH"), *new) if p])
        importlib.invalidate_caches()
        return True

    def replaced(self) -> list[Path]:
        """The folders another process updated since this one began to import from them; each is named once."""
        changed = [f for f in self.folders() if f in self._used and self._used[f] != _inode(f)]
        self._used.update({f: _inode(f) for f in changed})
        return changed

    def outdated(self, folder: Path) -> bool:
        """Whether the copy in a folder of ``folder_of`` differs from the platform's own sources: the plugin, or one it
        requires and brought along. The files are compared, since a plugin's version rarely changes with its code.
        Packages from the index are not looked at. False when the server has no sources to compare with."""
        for package in folder.glob("modelwright_*"):
            source = self.sources / package.name.replace("_", "-") / "src" / package.name
            if package.is_dir() and source.is_dir() and _code(package) != _code(source):
                return True
        return False

    def status(self, name: str) -> InstallStatus:
        with self._lock:
            return self._status.get(name, InstallStatus())

    def why_not(self, plugin: FirstPartyPlugin) -> str:
        """Why this plugin cannot be installed from the screen; empty when it can."""
        if not self.enabled:
            return "Installing from this screen is turned off (PLUGINS_INSTALL=false)."
        if shutil.which("uv") is None:
            return "The server has no uv, which installs packages."
        if not (self._source(plugin) / "pyproject.toml").is_file() or not (self.project / "uv.lock").is_file():
            return "This server was set up without the plugins' source code."
        return ""

    # ---- uninstalling ----------------------------------------------------------------------------------------

    def folder_of(self, plugin_id: str, location: Path) -> Path | None:
        """The folder this installer made for the plugin, when its package at ``location`` is the one in it."""
        folder = location.resolve()
        own = folder.parent == self.packages.resolve() and plugin_id == f"modelwright-{folder.name}"
        return folder if own and first_party(folder.name) else None

    def uninstall(self, folder: Path) -> None:
        """Delete a folder of ``folder_of`` and forget the plugin's code in this process, so that installing it again
        runs the new copy. Packages it brought that are imported already stay loaded until the server restarts."""
        with tempfile.TemporaryDirectory(prefix=f".{folder.name}-", dir=self.packages) as scratch:
            folder.rename(Path(scratch) / "old")
        gone = {str(self.packages / folder.name), str(folder)}
        self._used.pop(self.packages / folder.name, None)
        sys.path[:] = [p for p in sys.path if p not in gone]
        children = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        os.environ["PYTHONPATH"] = os.pathsep.join(p for p in children if p and p not in gone)
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if name.startswith("modelwright_") and file and folder in Path(file).resolve().parents:
                del sys.modules[name]
        importlib.invalidate_caches()
        with self._lock:
            self._status.pop(folder.name, None)
        logger.info("Uninstalled the plugin in %s", folder)

    # ---- installing ------------------------------------------------------------------------------------------

    def begin(self, plugin: FirstPartyPlugin, *, on_server: bool = False) -> None:
        """Mark it as installing; PluginInstallError when it cannot be, or already is. ``on_server``: its package is
        there already, so nothing is needed to install it."""
        reason = "" if on_server else self.why_not(plugin)
        if reason:
            raise PluginInstallError(reason)
        with self._lock:
            if self._status.get(plugin.name, InstallStatus()).state == "installing":
                raise PluginInstallError(f"{plugin.label} is being installed already.")
            self._status[plugin.name] = InstallStatus("installing")

    def finish(self, plugin: FirstPartyPlugin, error: str = "") -> None:
        with self._lock:
            self._status[plugin.name] = InstallStatus("failed", error) if error else InstallStatus("installed")

    def install(self, plugin: FirstPartyPlugin) -> None:
        """Put the plugin and what it needs in its folder (blocking): packages, and copies of the first-party plugins it
        requires (Python ignores the links of editable installs there). A failure leaves an earlier copy as it was."""
        self.packages.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{plugin.name}-", dir=self.packages) as scratch:
            pins, target = Path(scratch) / "pins.txt", Path(scratch) / "packages"
            pins.write_text(self._pins(plugin), encoding="utf-8")
            self._run(["uv", "pip", "install", "--python", sys.executable, "--target", str(target), "--no-editable",
                       "--constraint", str(pins), str(self._source(plugin))])  # fmt: skip
            folder = self.packages / plugin.name
            if folder.exists():
                folder.rename(Path(scratch) / "old")
            target.rename(folder)
        self._used[folder] = _inode(folder)
        logger.info("Installed the plugin %s in %s", plugin.name, folder)
        self.use_installed()
        importlib.invalidate_caches()

    def _source(self, plugin: FirstPartyPlugin) -> Path:
        return self.sources / f"modelwright-{plugin.name}"

    def _pins(self, plugin: FirstPartyPlugin) -> str:
        """The lock file's version of every package the plugin may bring."""
        exported = self._run(["uv", "export", "--frozen", "--no-dev", "--no-hashes", "--no-header", "--no-annotate",
                              "--no-emit-project", "--extra", plugin.extra])  # fmt: skip
        return "\n".join(
            line for line in exported.splitlines() if "==" in line and not line.startswith(("-", ".", "/"))
        )

    def _run(self, command: list[str]) -> str:
        try:
            done = subprocess.run(  # a fixed program; the only variable part is a name from FIRST_PARTY
                command, cwd=self.project, capture_output=True, text=True, timeout=INSTALL_TIMEOUT_SECONDS, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise PluginInstallError(f"It took longer than {INSTALL_TIMEOUT_SECONDS // 60} minutes.") from exc
        except OSError as exc:
            raise PluginInstallError(f"uv could not be started: {exc}") from exc
        if done.returncode:
            logger.error("%s failed (%s): %s", " ".join(command[:3]), done.returncode, done.stderr)
            raise PluginInstallError(done.stderr.strip()[-MAX_MESSAGE_CHARS:] or f"uv ended with {done.returncode}")
        return done.stdout
