"""Plugins (d18 §6): third-party component packs and cloud deployment targets with a versioned manifest."""

from __future__ import annotations

from backend.core.features.plugins.registry import PluginRegistry
from backend.core.platform.config import settings

_registry: PluginRegistry | None = None


def get_plugin_registry() -> PluginRegistry:
    """The process-wide registry, created on first use from the settings."""
    global _registry
    if _registry is None:
        _registry = PluginRegistry(
            settings.RUNTIME_PATH / "plugins",
            allow_directory=settings.PLUGINS_ALLOW_DIRECTORY,
            enabled=settings.PLUGINS_ENABLED,
        )
    return _registry
