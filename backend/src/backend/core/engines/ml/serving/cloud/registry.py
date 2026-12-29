"""The cloud deployment targets by id, and whether each can be used here (its plugin and its SDK are installed).

The core has no target of its own: plugins of kind ``deployment_target`` add them (``register_target``), such as the
managed clouds of ``plugins/modelwright-cloud``. The targets of a first-party plugin that is not installed are still
known here, so a deployment made with one is never mistaken for a local one and names the plugin to install.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.core.engines.ml.serving.cloud.base import CloudConfigError, CloudTarget
from backend.core.platform.first_party import install_hint, provided, provider

KIND = "deployment_target"
CLOUD_TARGETS: dict[str, type[CloudTarget]] = {}


def register_target(target: type[CloudTarget]) -> Callable[[], None]:
    """Add a deployment target (a plugin's); returns the undo. A taken id is refused."""
    if target.id in CLOUD_TARGETS:
        raise ValueError(f"deployment target {target.id!r} is already registered")
    CLOUD_TARGETS[target.id] = target

    def undo() -> None:
        CLOUD_TARGETS.pop(target.id, None)

    return undo


def is_cloud_target(target_id: str | None) -> bool:
    """Whether this is a managed cloud's target, its plugin installed or not."""
    key = str(target_id or "").lower()
    return key in CLOUD_TARGETS or provider(KIND, key) is not None


def target_labels(target_id: str) -> tuple[str, str]:
    """(short label, label) of a cloud target, its plugin installed or not."""
    target = CLOUD_TARGETS.get(target_id)
    if target is not None:
        return target.short_label, target.label
    plugin = provider(KIND, target_id)
    label = plugin.provides[KIND][target_id] if plugin is not None else target_id
    return label, label


def get_target(target_id: str, **dependencies: Any) -> CloudTarget:
    """A target instance; ``dependencies`` replace its provider clients (tests)."""
    key = target_id.lower()
    if key in CLOUD_TARGETS:
        return CLOUD_TARGETS[key](**dependencies)
    plugin = provider(KIND, key)
    if plugin is not None:
        raise CloudConfigError(f"{plugin.provides[KIND][key]} is not available: {install_hint(plugin)}")
    raise CloudConfigError(f"Unknown cloud target {target_id!r} ({', '.join(CLOUD_TARGETS) or 'none installed'})")


def catalog() -> list[dict[str, Any]]:
    """Every cloud target with its labels and availability, for the stage catalog; those of a plugin that is not
    installed are unavailable, with the plugin to install."""
    rows = []
    for target in CLOUD_TARGETS.values():
        state = target.availability()
        rows.append(
            {
                "id": target.id,
                "label": target.label,
                "short_label": target.short_label,
                "available": state.available,
                "reason": state.reason,
                "required_settings": list(target.required_settings),
                "default_instance_type": target.default_instance_type,
            }
        )
    rows.extend(
        {
            "id": target_id,
            "label": label,
            "short_label": label,
            "available": False,
            "reason": install_hint(plugin),
            "required_settings": [],
            "default_instance_type": "",
        }
        for target_id, label, plugin in provided(KIND)
        if target_id not in CLOUD_TARGETS
    )
    return rows
