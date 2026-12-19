"""The cloud deployment targets by id, and whether each can be used here (its SDK is installed)."""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.serving.cloud.azure_ml import AzureMlTarget
from backend.core.engines.ml.serving.cloud.base import CloudConfigError, CloudTarget
from backend.core.engines.ml.serving.cloud.huggingface import HuggingFaceTarget
from backend.core.engines.ml.serving.cloud.sagemaker import SageMakerTarget
from backend.core.engines.ml.serving.cloud.vertex_ai import VertexAiTarget

CLOUD_TARGETS: dict[str, type[CloudTarget]] = {
    target.id: target for target in (SageMakerTarget, AzureMlTarget, VertexAiTarget, HuggingFaceTarget)
}


def is_cloud_target(target_id: str | None) -> bool:
    return str(target_id or "").lower() in CLOUD_TARGETS


def get_target(target_id: str, **dependencies: Any) -> CloudTarget:
    """A target instance; ``dependencies`` replace its provider clients (tests)."""
    try:
        return CLOUD_TARGETS[target_id.lower()](**dependencies)
    except KeyError:
        raise CloudConfigError(f"Unknown cloud target {target_id!r} ({', '.join(CLOUD_TARGETS)})") from None


def catalog() -> list[dict[str, Any]]:
    """Every cloud target with its labels and availability (the stage catalog and the Deployments screen)."""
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
    return rows
