"""Plugins (d18 §6): third-party component packs and cloud deployment targets with a versioned manifest."""

from __future__ import annotations

from pathlib import Path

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
        )
    return _registry


def ensure_plugins_loaded() -> None:
    """Load the enabled plugins in this process once, without writing the plugin state: for the processes besides
    the API that run plugin code (a data-pipeline preview, a pipeline worker running a stage)."""
    registry = get_plugin_registry()
    if not registry.started:
        registry.startup(persist=False)


def ensure_known(modality: str | None = None, program: str | None = None) -> None:
    """Load the enabled plugins when a step names a modality or training program this process does not know: on a
    pipeline worker, those a plugin adds are registered only once the plugins load (D27 §5)."""
    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.engines.ml.training.programs import PROGRAMS

    if (modality and modality not in MODALITIES) or (program and program not in PROGRAMS):
        ensure_plugins_loaded()
