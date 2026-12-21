"""What the checkpoint routes call: the project's retention policy (read, validated write) and the policy as the
Checkpoints screen and the training handler use it."""

from __future__ import annotations

from typing import Any

from backend.core.engines.ml.training.retention import RetentionPolicy
from backend.core.features.checkpoints.store import ProjectSettingsStore
from backend.core.pipeline.engine.run_insights import METRIC_LABELS

MAX_KEEP_BEST = 50
MAX_QUOTA_BYTES = 2**50  # 1 PiB: a typo guard, not a limit anyone reaches


class RetentionPolicyError(ValueError):
    """A retention policy with invalid values; the message says what to change."""


class CheckpointService:
    """Per-project checkpoint retention."""

    def __init__(self, store: ProjectSettingsStore) -> None:
        self.store = store

    async def policy(self, project_id: str) -> RetentionPolicy:
        """The project's policy (the default when none was saved)."""
        return await self.store.retention(project_id)

    async def quota(self, project_id: str) -> int | None:
        """The project's checkpoint quota in bytes, None when it has none."""
        return await self.store.quota(project_id)

    async def retention(self, project_id: str) -> dict[str, Any]:
        """The policy and the quota as the ``CheckpointRetentionPolicy`` contract."""
        return {**(await self.policy(project_id)).to_dict(), "quota_bytes": await self.quota(project_id)}

    async def set_retention(self, project_id: str, body: dict[str, Any], user: str | None) -> dict[str, Any]:
        """Validate and save the policy and the quota (``quota_bytes`` null removes it)."""
        keep_best = int(body["keep_best"])
        if not 0 <= keep_best <= MAX_KEEP_BEST:
            raise RetentionPolicyError(f"keep_best must be between 0 and {MAX_KEEP_BEST}")
        metric = str(body["metric"])
        if metric not in METRIC_LABELS:
            raise RetentionPolicyError(f"Unknown metric {metric!r}; use one of {', '.join(METRIC_LABELS)}")
        quota = body.get("quota_bytes")
        if quota is not None and not 0 < int(quota) <= MAX_QUOTA_BYTES:
            raise RetentionPolicyError(f"quota_bytes must be between 1 and {MAX_QUOTA_BYTES} (or null for no quota)")
        policy = RetentionPolicy(
            keep_best=keep_best,
            metric=metric,
            mode="min" if body["mode"] == "min" else "max",
            keep_last=bool(body["keep_last"]),
        )
        await self.store.set_retention(project_id, policy, user)
        await self.store.set_quota(project_id, None if quota is None else int(quota), user)
        return {**policy.to_dict(), "quota_bytes": None if quota is None else int(quota)}
