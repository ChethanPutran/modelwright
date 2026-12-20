"""The Rollout screen's operations: start, list, view, per-version series and the pause/resume/promote/rollback controls.

A rollout replaces the deployment's served registry version (the baseline) with a newer version of the same registered
model (the candidate) in stages. Views are computed per request from the rollout rows and the per-version buckets.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from backend.core.features.deployment.deployments import Deployments
from backend.core.features.monitoring import MonitoringStore, merge, percentile, traffic
from backend.core.features.registry.store import ARCHIVED, RegistryNotFoundError, RegistryStore
from backend.core.features.rollouts import guardrails, plans
from backend.core.features.rollouts.engine import RolloutEngine, current_stage, minute_floor
from backend.core.features.rollouts.store import RolloutStore
from backend.core.features.rollouts.traffic import TrafficControl, TrafficError

ACTIONS = ("pause", "resume", "promote", "rollback")
SERIES_METRICS = ("latency_p95_ms", "latency_p50_ms", "error_rate")
MAX_SERIES_POINTS = 60
ENDED_STATUSES = ("rolled_back", "failed")  # a rollout in one of these is not in its current stage any more
STARTING_NOTE = "Starting the candidate container"


class RolloutError(ValueError):
    """A rollout request that cannot be done, explained."""


class RolloutConflictError(RolloutError):
    """The request clashes with the rollout's state (or another active rollout)."""


def _errors_tile(key: str, version: int, buckets: list[dict[str, Any]]) -> dict[str, Any]:
    requests = sum(b["requests"] for b in buckets)
    errors = sum(b["errors"] for b in buckets)
    return {
        "key": key,
        "label": f"Errors v{version}",
        "display": f"{errors / requests * 100:.1f}%" if requests else "—",
        "detail": f"{errors:,} of {requests:,}" if requests else "no requests yet",
    }


def _value(metric: str, buckets: list[dict[str, Any]]) -> float | None:
    if metric == "error_rate":
        totals = traffic(buckets)
        return round(totals["error_rate"], 4) if totals["requests"] else None
    return percentile(merge(b["latency_hist"] for b in buckets), 0.5 if metric == "latency_p50_ms" else 0.95)


def _points(metric: str, buckets: list[dict[str, Any]], start: datetime, end: datetime) -> list[dict[str, Any]]:
    minutes = max(1, int((end - start).total_seconds() // 60) + 1)
    spacing = timedelta(minutes=-(-minutes // MAX_SERIES_POINTS))
    count = -(-minutes * 60 // int(spacing.total_seconds()))
    groups: list[list[dict[str, Any]]] = [[] for _ in range(max(1, count))]
    for bucket in buckets:
        index = int((bucket["bucket_start"] - start) // spacing)
        if 0 <= index < len(groups):
            groups[index].append(bucket)
    return [{"t": start + i * spacing, "v": _value(metric, group)} for i, group in enumerate(groups)]


class RolloutService:
    """Rollouts of the project's deployments."""

    def __init__(
        self,
        store: RolloutStore,
        engine: RolloutEngine,
        deployments: Deployments,
        registry: RegistryStore,
        monitoring: MonitoringStore,
        traffic_control: TrafficControl,
    ) -> None:
        self.store = store
        self.engine = engine
        self.deployments = deployments
        self.registry = registry
        self.monitoring = monitoring
        self.traffic = traffic_control

    async def create(
        self, project_id: str, deployment_id: str, request: dict[str, Any], started_by: str | None
    ) -> dict[str, Any]:
        """Validate and record a rollout, then start its candidate in the background; returns its view."""
        step = await self.deployments.step(project_id, deployment_id)
        if step.get("status") != "completed":
            raise RolloutError("Only a running deployment can be rolled out to")
        name, baseline, _ = await self.deployments.current_version(project_id, step)
        if name is None or baseline is None:
            raise RolloutError("The deployed model is not a registered model version; register it first")
        candidate = int(request["candidate_version"])
        if candidate == baseline:
            raise RolloutError(f"v{candidate} is already the deployed version")
        try:
            version = await self.registry.get_version(project_id, name, candidate)
        except RegistryNotFoundError as exc:
            raise RolloutError(f"{name} has no version {candidate}") from exc
        if version["stage"] == ARCHIVED:
            raise RolloutError(f"v{candidate} is archived")
        dep_id = str(step["job_id"])
        if await self.store.active(dep_id):
            raise RolloutConflictError("This deployment already has an active rollout")
        try:
            self.traffic.check(step)
        except TrafficError as exc:
            raise RolloutError(str(exc)) from exc
        strategy = request["strategy"]
        try:
            stages = plans.stages_for(strategy, request.get("stages"))
            rails = plans.guardrails_for(request.get("guardrails"))
        except plans.RolloutPlanError as exc:
            raise RolloutError(str(exc)) from exc
        keep = request.get("keep_baseline_days")
        keep = plans.DEFAULT_KEEP_BASELINE_DAYS if keep is None else int(keep)
        stages[0]["note"] = STARTING_NOTE
        if len(stages) > 1:
            stages[-1]["note"] = plans.keep_note(baseline, keep)
        rollback_after = request.get("rollback_after_minutes")
        created = await self.store.create(
            {
                "project_id": project_id,
                "deployment_id": dep_id,
                "model_name": name,
                "baseline_version": baseline,
                "candidate_version": candidate,
                "strategy": strategy,
                "status": "running",
                "candidate_percent": 0,
                "guardrails": rails,
                "rollback_after_minutes": (
                    plans.DEFAULT_ROLLBACK_AFTER_MINUTES if rollback_after is None else int(rollback_after)
                ),
                "rollback_notifies_team": True,
                "keep_baseline_days": keep,
                "started_by": started_by,
            },
            stages,
            datetime.now(UTC),
        )
        self.engine.launch(created, str(version["model_uri"]))
        return await self.view(created)

    async def page(
        self, project_id: str, deployment_id: str, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """A page of the deployment's rollout summaries, the active one first."""
        step = await self.deployments.step(project_id, deployment_id)
        rows, more = await self.store.page(project_id, str(step["job_id"]), offset, limit)
        return [self.summary(r) for r in rows], more

    async def active_id(self, deployment_id: str) -> str | None:
        """The active rollout of a deployment (the Deployments screen's ``active_rollout_id``)."""
        active = await self.store.active(deployment_id)
        return active[0]["rollout_id"] if active else None

    @staticmethod
    def summary(rollout: dict[str, Any]) -> dict[str, Any]:
        """The RolloutSummary view."""
        keys = (
            "rollout_id",
            "deployment_id",
            "model_name",
            "baseline_version",
            "candidate_version",
            "strategy",
            "status",
            "candidate_percent",
            "started_at",
            "started_by",
            "ended_at",
        )
        return {k: rollout[k] for k in keys}

    async def get(self, project_id: str, rollout_id: str) -> dict[str, Any]:
        """One rollout's full view."""
        return await self.view(await self.store.get(rollout_id, project_id))

    async def view(self, rollout: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
        """The Rollout view: stages, guardrails on the current stage's candidate traffic, comparison tiles."""
        now = now or datetime.now(UTC)
        stage = current_stage(rollout)
        dep_id, candidate = rollout["deployment_id"], rollout["candidate_version"]
        since = minute_floor(stage["started_at"] if stage and stage["started_at"] else rollout["started_at"])
        began = minute_floor(rollout["started_at"])
        until = rollout["ended_at"]
        candidate_buckets = await self.monitoring.buckets(dep_id, since, until, model_version=candidate)
        whole_candidate = await self.monitoring.buckets(dep_id, began, until, model_version=candidate)
        whole_baseline = await self.monitoring.buckets(dep_id, began, until, model_version=rollout["baseline_version"])
        active = rollout["status"] in ("running", "paused")
        last = len(rollout["stages"]) - 1
        next_action, next_percent = None, None
        if active and stage is not None:
            if stage["position"] == last:
                next_action = "complete"
            else:
                next_action, next_percent = "promote", rollout["stages"][stage["position"] + 1]["percent"]
        return {
            "summary": self.summary(rollout),
            "stages": [
                {
                    "percent": s["percent"],
                    "soak_minutes": s["soak_minutes"],
                    "status": "stopped"
                    if s["status"] == "current" and rollout["status"] in ENDED_STATUSES
                    else s["status"],
                    "started_at": s["started_at"],
                    "elapsed_minutes": (
                        int((now - s["started_at"]).total_seconds() // 60)
                        if s["status"] == "current" and s["started_at"] and rollout["status"] not in ENDED_STATUSES
                        else None
                    ),
                    "note": s["note"],
                }
                for s in rollout["stages"]
            ],
            "guardrails": [guardrails.check(g, candidate_buckets, candidate) for g in rollout["guardrails"]],
            "rollback_after_minutes": rollout["rollback_after_minutes"] or plans.DEFAULT_ROLLBACK_AFTER_MINUTES,
            "rollback_notifies_team": rollout["rollback_notifies_team"],
            # Agreement between the versions needs both to answer the same request (shadow traffic): ISS-0168.
            "tiles": [
                _errors_tile("errors_baseline", rollout["baseline_version"], whole_baseline),
                _errors_tile("errors_candidate", candidate, whole_candidate),
            ],
            "next_action": next_action,
            "next_percent": next_percent,
        }

    async def series(self, project_id: str, rollout_id: str, metric: str) -> dict[str, Any]:
        """Per-version series of ``metric`` since the rollout started (until it ended)."""
        if metric not in SERIES_METRICS:
            raise RolloutError(f"Unknown metric {metric!r}; use one of {', '.join(SERIES_METRICS)}")
        rollout = await self.store.get(rollout_id, project_id)
        start = minute_floor(rollout["started_at"])
        end = rollout["ended_at"] or datetime.now(UTC)
        dep_id = rollout["deployment_id"]
        out: dict[str, Any] = {"metric": metric}
        for key, version in (("baseline", rollout["baseline_version"]), ("candidate", rollout["candidate_version"])):
            buckets = await self.monitoring.buckets(dep_id, start, end + timedelta(minutes=1), model_version=version)
            out[key] = _points(metric, buckets, start, end)
        return out

    async def control(self, project_id: str, rollout_id: str, action: str) -> dict[str, Any]:
        """pause | resume | promote | rollback."""
        if action not in ACTIONS:
            raise RolloutError(f"Unknown action {action!r}; use one of {', '.join(ACTIONS)}")
        rollout = await self.store.get(rollout_id, project_id)
        status = rollout["status"]
        if status not in ("running", "paused"):
            raise RolloutConflictError(f"The rollout is {status.replace('_', ' ')}; it can no longer change")
        now = datetime.now(UTC)
        try:
            if action == "pause":
                if status != "running":
                    raise RolloutConflictError("The rollout is already paused")
                rollout = await self.store.update(rollout_id, {"status": "paused"})
            elif action == "resume":
                if status != "paused":
                    raise RolloutConflictError("The rollout is not paused")
                stage = current_stage(rollout)
                restart = {stage["position"]: {"started_at": now}} if stage else None  # the soak starts again
                rollout = await self.store.update(rollout_id, {"status": "running"}, restart)
            elif action == "promote":
                rollout = await self.engine.advance(rollout, now)
            else:
                rollout = await self.engine.rollback(rollout, now)
        except TrafficError as exc:
            raise RolloutConflictError(str(exc)) from exc
        return await self.view(rollout, now)
