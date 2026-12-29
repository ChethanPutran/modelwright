"""Plugins (d18 §6): third-party component packs and cloud deployment targets with a versioned manifest."""

from __future__ import annotations

from pathlib import Path

from backend.core.engines.ml.training.distributed import PROCESS_SETUP
from backend.core.features.plugins.installer import PluginInstaller
from backend.core.features.plugins.registry import PluginRegistry
from backend.core.platform.config import settings

_registry: PluginRegistry | None = None


def get_plugin_registry() -> PluginRegistry:
    """The process-wide registry, created on first use from the settings."""
    global _registry
    if _registry is None:
        _registry = PluginRegistry(
            Path(settings.RUNTIME_PATH) / "plugins",
            allow_directory=settings.PLUGINS_ALLOW_DIRECTORY,
            enabled=settings.PLUGINS_ENABLED,
            installer=PluginInstaller(Path(settings.RUNTIME_PATH) / "plugin_packages", enabled=settings.PLUGINS_INSTALL),
        )
    return _registry


def ensure_plugins_loaded() -> None:
    """Load the enabled plugins in this process once, without writing the plugin state: for the processes besides
    the API that run plugin code (a data-pipeline preview, a pipeline worker running a stage). A plugin installed from
    the Plugins screen since then is loaded too, and one updated there is loaded again, so a worker need not be
    restarted."""
    registry = get_plugin_registry()
    installed_since = registry.installer is not None and registry.installer.use_installed()
    if not registry.started or installed_since:
        registry.startup(persist=False)
    _reload_updated(registry)


def _reload_updated(registry: PluginRegistry) -> None:
    for folder in registry.installer.replaced() if registry.installer is not None and registry.started else []:
        registry.reload(folder, persist=False)


PROCESS_SETUP.append(ensure_plugins_loaded)  # the processes of a run on several GPUs read the graph and data too


def ensure_known(
    modality: str | None = None,
    program: str | None = None,
    optimization: str | None = None,
    model_path: str | None = None,
) -> None:
    """Load the enabled plugins when a step names a modality, training program or optimization this process does not
    know, or reads a model a plugin made: on a pipeline worker, what a plugin adds is registered only once the plugins
    load (D27 §5)."""
    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS
    from backend.core.engines.ml.optimization.optimize import SUPPORTED
    from backend.core.engines.ml.runtime.made_by import made_by_plugin
    from backend.core.engines.ml.training.programs import PROGRAMS

    if _registry is not None:
        _reload_updated(_registry)
    if (
        (modality and modality not in MODALITIES)
        or (program and program not in PROGRAMS)
        or (optimization and optimization not in SUPPORTED and optimization not in OPTIMIZATIONS)
        or (model_path and made_by_plugin(model_path))
    ):
        ensure_plugins_loaded()
