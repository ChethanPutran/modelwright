"""The cloud compute targets by id and whether each can be used here (like the deployment targets' registry).

A machine reached over SSH is built in; plugins of kind ``compute_provider`` add providers that rent machines
(``register_provider``), such as Lambda Cloud and RunPod in ``plugins/modelwright-cloud``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.core.pipeline.compute.cloud.base import CloudComputeConfigError, CloudComputeTarget
from backend.core.pipeline.compute.cloud.ssh_gpu import SshGpuTarget
from backend.core.platform.first_party import install_hint, provided, provider

KIND = "compute_provider"
CLOUD_COMPUTE_TARGETS: dict[str, type[CloudComputeTarget]] = {SshGpuTarget.id: SshGpuTarget}
# Designed, not built: listed as "coming soon" and refused clearly if forced.
PLANNED_TARGETS: dict[str, str] = {}


def register_provider(target: type[CloudComputeTarget]) -> Callable[[], None]:
    """Add a provider of GPU machines (a plugin's); returns the undo. A taken id is refused."""
    if target.id in CLOUD_COMPUTE_TARGETS:
        raise ValueError(f"compute provider {target.id!r} is already registered")
    CLOUD_COMPUTE_TARGETS[target.id] = target

    def undo() -> None:
        CLOUD_COMPUTE_TARGETS.pop(target.id, None)

    return undo


def get_target(target_id: str, **dependencies: Any) -> CloudComputeTarget:
    """A target instance; ``dependencies`` replace its clients (tests)."""
    key = target_id.lower()
    if key in PLANNED_TARGETS:
        raise CloudComputeConfigError(f"{PLANNED_TARGETS[key]} are planned, not implemented yet")
    if key in CLOUD_COMPUTE_TARGETS:
        return CLOUD_COMPUTE_TARGETS[key](**dependencies)
    plugin = provider(KIND, key)
    if plugin is not None:
        raise CloudComputeConfigError(f"{plugin.provides[KIND][key]} are not available: {install_hint(plugin)}")
    raise CloudComputeConfigError(f"Unknown cloud compute target {target_id!r} ({', '.join(CLOUD_COMPUTE_TARGETS)})")


def catalog() -> list[dict[str, Any]]:
    """Every target with its availability, for the Compute screen; those of a plugin that is not installed are
    unavailable, with the plugin to install."""
    rows: list[dict[str, Any]] = []
    for target in CLOUD_COMPUTE_TARGETS.values():
        state = target.availability()
        rows.append(
            {
                "id": target.id,
                "label": target.label,
                "state": "available" if state.available else "unavailable",
                "reason": state.reason,
                "required_settings": list(target.required_settings),
                "fields": [dict(f) for f in target.fields],
            }
        )
    rows.extend(
        {
            "id": target_id,
            "label": label,
            "state": "unavailable",
            "reason": install_hint(plugin),
            "required_settings": [],
            "fields": [],
        }
        for target_id, label, plugin in provided(KIND)
        if target_id not in CLOUD_COMPUTE_TARGETS
    )
    rows.extend(
        {"id": i, "label": label, "state": "coming_soon", "reason": "", "required_settings": [], "fields": []}
        for i, label in PLANNED_TARGETS.items()
    )
    return rows
