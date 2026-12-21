"""The cloud compute targets by id and whether each can be used here (like the deployment targets' registry)."""

from __future__ import annotations

from typing import Any

from backend.core.pipeline.compute.cloud.base import CloudComputeConfigError, CloudComputeTarget
from backend.core.pipeline.compute.cloud.lambda_cloud import LambdaCloudTarget
from backend.core.pipeline.compute.cloud.runpod import RunPodTarget
from backend.core.pipeline.compute.cloud.ssh_gpu import SshGpuTarget

CLOUD_COMPUTE_TARGETS: dict[str, type[CloudComputeTarget]] = {
    t.id: t for t in (SshGpuTarget, LambdaCloudTarget, RunPodTarget)
}
# Designed, not built: listed as "coming soon" and refused clearly if forced.
PLANNED_TARGETS: dict[str, str] = {}


def get_target(target_id: str, **dependencies: Any) -> CloudComputeTarget:
    """A target instance; ``dependencies`` replace its clients (tests)."""
    key = target_id.lower()
    if key in PLANNED_TARGETS:
        raise CloudComputeConfigError(f"{PLANNED_TARGETS[key]} are planned, not implemented yet")
    try:
        return CLOUD_COMPUTE_TARGETS[key](**dependencies)
    except KeyError:
        raise CloudComputeConfigError(
            f"Unknown cloud compute target {target_id!r} ({', '.join(CLOUD_COMPUTE_TARGETS)})"
        ) from None


def catalog() -> list[dict[str, Any]]:
    """Every target with its availability, for the Compute screen."""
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
        {"id": i, "label": label, "state": "coming_soon", "reason": "", "required_settings": [], "fields": []}
        for i, label in PLANNED_TARGETS.items()
    )
    return rows
