"""The versioned plugin manifest and its validation (d18 §6).

A plugin describes itself with a manifest: its name, version, the kinds of things it adds, the plugin API it was
written for and the permissions it asks for. The platform validates the manifest before it runs any plugin code.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# 2.2 added ``requires``, 2.3 the kind ``finetuning``, 2.4 ``scraper``, 2.5 ``feature``, 2.6 ``generator``,
# 2.7 ``compute_provider``, 2.8 ``compute_runtime``, 2.9 ``tracker``,
# 2.10 ``serving_runtime``, 2.11 the judge of ``evaluator``, 2.12 ``pipeline_component``.
PLUGIN_API_VERSION = "2.12"
# The oldest major version still loaded: 2.0 only added kinds (D27 §5), so a plugin written for 1.x keeps working.
OLDEST_PLUGIN_API_MAJOR = 1
ENTRY_POINT_GROUP = "modelwright.plugins"
MANIFEST_FILE = "plugin.json"
PLUGIN_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_VERSION = re.compile(r"^\d+\.\d+\.\d+([-+.][0-9A-Za-z.-]+)?$")
_API_VERSION = re.compile(r"^(\d+)(?:\.(\d+))?$")

PluginKindId = Literal[
    "component", "stage", "connector", "metric", "deployment_target", "data_framework", "data_step",
    "processing_engine", "data_verifier",
    # Plugin API 2.0 (D27 §5)
    "modality", "training_program", "optimization", "execution_backend", "storage_backend", "environment",
    "evaluator", "content",
    # Plugin API 2.1
    "training_backend",
    # Plugin API 2.3
    "finetuning",
    # Plugin API 2.4
    "scraper",
    # Plugin API 2.5
    "feature",
    # Plugin API 2.6
    "generator",
    # Plugin API 2.7
    "compute_provider",
    # Plugin API 2.8
    "compute_runtime",
    # Plugin API 2.9
    "tracker",
    # Plugin API 2.10
    "serving_runtime",
    # Plugin API 2.12
    "pipeline_component",
]
# Kinds the platform has a registry for. The others are valid in a manifest, but a plugin declaring one is marked
# incompatible until that registry exists, rather than loading and silently doing nothing.
SUPPORTED_KINDS: frozenset[str] = frozenset({
    "component", "deployment_target", "data_framework", "data_step", "processing_engine", "data_verifier",
    "modality", "training_program", "optimization", "evaluator", "content", "stage", "environment",
    "execution_backend", "storage_backend", "connector", "metric", "training_backend", "finetuning",
    "scraper", "feature", "generator", "compute_provider",
    "compute_runtime", "tracker", "serving_runtime", "pipeline_component",
})
PluginPermissionId = Literal["network", "gpu", "secrets"]


class PluginPermissionRequest(BaseModel):
    """One permission a plugin asks for; an admin approves it before the plugin can be enabled."""

    model_config = ConfigDict(extra="forbid")

    id: PluginPermissionId
    detail: str = Field(min_length=1, max_length=300)


class PluginManifest(BaseModel):
    """A plugin's self-description (``MANIFEST`` of an entry-point module, or ``plugin.json`` of a folder plugin)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=PLUGIN_NAME_PATTERN, description="unique id of the plugin")
    version: str = Field(description="semantic version, e.g. 0.3.1")
    description: str = Field("", max_length=500)
    kinds: list[PluginKindId] = Field(min_length=1)
    plugin_api: str = Field(PLUGIN_API_VERSION, description="the plugin API version it was written for, e.g. '1.0'")
    permissions: list[PluginPermissionRequest] = Field(default_factory=list)
    requires: list[str] = Field(
        default_factory=list, description="ids of the plugins this one builds on; it loads after them, and not without them"
    )
    entry: str = Field("plugin.py", description="folder plugins only: the Python file with register(context)")

    @field_validator("version")
    @classmethod
    def _semver(cls, value: str) -> str:
        if not _VERSION.match(value):
            raise ValueError(f"version must look like 1.2.3, got {value!r}")
        return value

    @field_validator("plugin_api")
    @classmethod
    def _api(cls, value: str) -> str:
        if not _API_VERSION.match(value):
            raise ValueError(f"plugin_api must look like '1' or '1.0', got {value!r}")
        return value

    @field_validator("entry")
    @classmethod
    def _entry(cls, value: str) -> str:
        if "/" in value or "\\" in value or ".." in value or not value.endswith(".py"):
            raise ValueError("entry must be the name of a .py file inside the plugin folder")
        return value

    @field_validator("kinds", "permissions", "requires")
    @classmethod
    def _unique(cls, value: list[Any]) -> list[Any]:
        keys = [getattr(v, "id", v) for v in value]
        if len(set(keys)) != len(keys):
            raise ValueError("entries must be unique")
        return value


def compatibility(manifest: PluginManifest) -> str | None:
    """Why the platform cannot run this plugin, or None when it can."""
    wanted = _API_VERSION.match(manifest.plugin_api)
    have = _API_VERSION.match(PLUGIN_API_VERSION)
    if wanted is None or have is None:
        return f"unreadable plugin API version {manifest.plugin_api!r}"
    wanted_major, wanted_minor = int(wanted[1]), int(wanted[2] or 0)
    have_major, have_minor = int(have[1]), int(have[2] or 0)
    if not OLDEST_PLUGIN_API_MAJOR <= wanted_major <= have_major:
        return f"built for plugin API {manifest.plugin_api}; this platform provides {PLUGIN_API_VERSION}"
    if wanted_major == have_major and wanted_minor > have_minor:
        return f"needs plugin API >= {manifest.plugin_api}; this platform provides {PLUGIN_API_VERSION}"
    unsupported = sorted(set(manifest.kinds) - SUPPORTED_KINDS)
    if unsupported:
        return f"kind {', '.join(unsupported)} has no registry in this platform version"
    return None
