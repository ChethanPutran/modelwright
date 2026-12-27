"""Gathers what the workspace screens summarise (runs, datasets, graphs, saved pipelines, members) from their stores
and hands it to ``core/features/workspace``: the sidebar, empty states, project overview, activity, notifications and search."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from backend.core.features.automations import get_automation_store
from backend.core.features.collaboration import derived, kinds
from backend.core.features.collaboration.store import get_collaboration_store
from backend.core.features.monitoring.store import get_monitoring_store
from backend.core.features.rollouts.store import get_rollout_store
from backend.core.features.workspace import empty_states, notifications, onboarding, overview, search, sidebar
from backend.core.features.workspace.store import get_workspace_store
from backend.core.platform.config import settings
from backend.core.tenancy.identity.store import Principal, get_identity_store
from backend.core.tenancy.preferences import get_preference_store
from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

# Runs read for the overview, activity, notifications and search (newest first).
RUN_SCAN = 500
PROJECT_STATS_RUN_SCAN = 500  # runs counted for a project's row on the Projects screen
AUTOMATION_RUN_SCAN = 100  # automation runs read for notifications
DEPLOYMENT_SCAN = 100  # deployment alerts and finished rollouts read for notifications
# Run outputs whose size is added up for the overview's storage tile.
ARTIFACT_SIZE_SCAN = 1000


def _local_size(paths: list[str]) -> int:
    """Bytes under the given local files and folders, each counted once (S3 outputs are not sized; ISS-0102)."""
    roots = sorted({os.path.normpath(p) for p in paths if p and "://" not in p})
    kept: list[str] = []
    for root in roots:
        if not any(root == k or root.startswith(k + os.sep) for k in kept):
            kept.append(root)
    total = 0
    for root in kept:
        path = Path(root)
        try:
            if path.is_file():
                total += path.stat().st_size
            elif path.is_dir():
                total += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        except OSError as exc:
            logger.warning("Could not size %s: %s", root, exc)
    return total


class WorkspaceController:
    """Read-only summaries of one project; the stores stay the source of truth."""

    @staticmethod
    def _orchestrator() -> Any:
        from backend.dependencies.controller import get_orchestrator

        return get_orchestrator()

    async def runs(self, project_id: str, limit: int = RUN_SCAN) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = await self._orchestrator().list_executions_with_history(
            limit=limit, project_id=project_id
        )
        return runs

    @staticmethod
    async def datasets(project_id: str) -> list[dict[str, Any]]:
        from backend.api.routes.datasets import get_dataset_controller

        return await get_dataset_controller().list(project_id)

    @staticmethod
    async def graphs(project_id: str) -> list[dict[str, Any]]:
        from backend.api.routes.model_studio import get_model_studio_controller

        return await get_model_studio_controller().list_graphs(project_id)

    @staticmethod
    async def members(project_id: str) -> list[dict[str, Any]]:
        """The project's members; everyone (enabled) is in the default project with their platform role."""
        store = get_identity_store()
        if project_id != DEFAULT_PROJECT:
            return await store.members(project_id)
        return [
            {"user_id": u["id"], "name": u["name"], "email": u["email"], "role": u["role"]}
            for u in await store.list_users()
            if not u["disabled"]
        ]

    async def project_stats(self, project_id: str) -> dict[str, Any]:
        """What the Projects screen lists beside a project: its newest run, run and artifact counts and when it last
        changed (null values when nothing ran)."""
        runs, artifacts = await asyncio.gather(self.runs(project_id, PROJECT_STATS_RUN_SCAN), self._count("count_artifacts", project_id))
        newest = runs[0] if runs else None
        last_run = None
        if newest:
            steps = newest.get("steps") or []
            failed = next((st for st in steps if st.get("status") == "failed"), None)
            running = next((st for st in steps if st.get("status") == "running"), None)
            progress = newest.get("progress")
            last_run = {
                "status": str(newest.get("status") or ""),
                "current_step": (running or {}).get("name"),
                "failed_step": (failed or {}).get("name"),
                "progress": float(progress) if isinstance(progress, int | float) else None,
            }
        modified = newest and (newest.get("ended_at") or newest.get("started_at"))
        return {"last_run": last_run, "runs": len(runs), "artifacts": artifacts, "modified_at": modified}

    async def _count(self, name: str, project_id: str) -> int:
        store = self._orchestrator().run_store
        if store is None:
            return 0
        count: int = await getattr(store, name)(project_id)
        return count

    # --- screens ---------------------------------------------------------------------------------------------------

    async def sidebar(self, project_id: str) -> dict[str, Any]:
        """Counts next to the sidebar items that have a store behind them, and the compute and executor lines."""
        import psutil

        from backend.core.pipeline.execution.gpus import gpu_devices

        datasets, graphs, definitions, runs, artifacts, gpus = await asyncio.gather(
            self.datasets(project_id),
            self.graphs(project_id),
            get_workspace_store().count_definitions(project_id),
            self._count("count_runs", project_id),
            self._count("count_artifacts", project_id),
            asyncio.to_thread(gpu_devices),
        )
        live = self._orchestrator().list_executions(limit=len(self._orchestrator().active_executions) or 1)
        backend = settings.ORCHESTRATION_BACKEND
        return {
            "counts": {
                "datasets": len(datasets),
                "builder": definitions,
                "studio": len(graphs),
                "runs": runs,
                "artifacts": artifacts,
            },
            "status": sidebar.compute_status(psutil.cpu_count(), gpus, backend),
            "executor": sidebar.executor_status(backend, settings.PIPELINE_WORKERS, sidebar.running_steps(live)),
        }

    async def empty_states(self, project_id: str) -> dict[str, Any]:
        project = await get_identity_store().project(project_id)
        name = project["name"] if project else project_id
        return empty_states.project_empty_states(name, await self._count("count_runs", project_id))

    async def overview(self, project_id: str, metric: str | None) -> dict[str, Any]:
        store = self._orchestrator().run_store
        runs, datasets, artifact_count = await asyncio.gather(
            self.runs(project_id), self.datasets(project_id), self._count("count_artifacts", project_id)
        )
        outputs = await store.artifacts(limit=ARTIFACT_SIZE_SCAN, project_id=project_id) if store is not None else []
        output_bytes = await asyncio.to_thread(_local_size, [a["uri"] for a in outputs])
        dataset_bytes = sum(int(d.get("size_bytes") or 0) for d in datasets)
        models, production = await self._production_model(project_id)
        return overview.project_overview(runs, artifact_count, dataset_bytes + output_bytes, metric, models, production)

    async def _production_model(self, project_id: str) -> tuple[dict[str, int] | None, dict[str, Any] | None]:
        """Model counts and the newest production version's card (with its first deployment), from the registry."""
        from backend.core.features.monitoring import traffic_24h
        from backend.dependencies import ship

        run_store = ship.get_run_store()
        store = ship.get_registry()
        registry = ship.get_model_registry(run_store, store, ship.get_reports(run_store, store))
        try:
            models = await registry.list_models(project_id)
        except SQLAlchemyError as exc:
            logger.error("Model registry unavailable for the overview: %s", exc)
            return None, None
        live = sorted((m for m in models if m.get("production_version")), key=lambda m: str(m.get("updated_at")))
        if not live:
            return overview.model_counts(models), None
        newest = live[-1]
        detail = await registry.version_detail(project_id, newest["name"], int(newest["production_version"]))
        deployment = traffic = None
        if detail.get("deployments"):
            deployment_id = str(detail["deployments"][0])
            monitoring = ship.get_monitoring_store_dep()
            deployments = ship.get_deployments(run_store, store, monitoring, ship.get_rollout_store_dep())
            deployment = await deployments.summary(project_id, deployment_id)
            traffic = await traffic_24h(monitoring, deployment_id)
        return overview.model_counts(models), overview.production_card(detail, deployment, traffic)

    async def activity(self, project_id: str, limit: int, cursor: str | None) -> dict[str, Any]:
        project, runs, datasets = await asyncio.gather(
            get_identity_store().project(project_id), self.runs(project_id), self.datasets(project_id)
        )
        comments = await get_collaboration_store().list_comments(project_id)
        events = overview.activity(project, runs, datasets) + overview.comment_events(comments)
        events += overview.promotion_events(await self._registry_models(project_id))
        events.sort(key=lambda e: (e["created_at"], e["id"]), reverse=True)
        return overview.page(events, limit, cursor)

    async def _registry_models(self, project_id: str) -> list[dict[str, Any]]:
        """The project's registered models with their versions; empty when the registry is unavailable."""
        from backend.dependencies import ship

        try:
            return await ship.get_registry().list_models(project_id)
        except SQLAlchemyError as exc:
            logger.error("Model registry unavailable for the activity feed: %s", exc)
            return []

    async def notifications(self, principal: Principal, project_id: str) -> list[dict[str, Any]]:
        runs, reads = await asyncio.gather(
            self.runs(project_id), get_workspace_store().read_state(principal.subject, project_id)
        )
        # Not in the gather: two stores migrating the same database at once would race in Alembic.
        automated = await get_automation_store().notified_runs(project_id, AUTOMATION_RUN_SCAN)
        found = notifications.from_runs(runs, project_id, reads)
        found += notifications.from_automation_runs(automated, project_id, reads)
        # Same reason: one store after the other.
        alerts = await get_monitoring_store().project_alerts(project_id, DEPLOYMENT_SCAN)
        rollouts = await get_rollout_store().ended(project_id, DEPLOYMENT_SCAN)
        stored = await get_collaboration_store().notifications_for(
            project_id, [i for i in (principal.user_id, principal.subject) if i]
        )
        found += derived.from_alerts(alerts, project_id, reads)
        found += derived.from_rollouts(rollouts, project_id, reads)
        found += derived.from_stored(stored, reads)
        found += await self._secret_rotations(project_id, principal, reads)
        disabled = await get_preference_store().disabled_notification_kinds(principal.subject)
        found = kinds.without_disabled(found, disabled)
        found.sort(key=lambda n: (n["created_at"], n["id"]), reverse=True)
        return found

    @staticmethod
    async def _secret_rotations(project_id: str, principal: Principal, reads: dict[str, bool]) -> list[dict[str, Any]]:
        """Rotation reminders; only maintainers and above see them, as only they can list secrets."""
        if not principal.can("deploy"):
            return []
        from backend.core.tenancy.secrets.store import get_secret_store

        try:
            secrets = await get_secret_store().list_secrets(project_id)
        except SQLAlchemyError:
            logger.exception("Secrets unavailable for rotation notifications")
            return []
        return derived.from_secret_rotations(secrets, project_id, reads)

    async def search(self, project_id: str, q: str, scope: str, limit: int) -> list[dict[str, Any]]:
        runs, definitions, graphs, datasets, members = await asyncio.gather(
            self.runs(project_id),
            get_workspace_store().list_definitions(project_id),
            self.graphs(project_id),
            self.datasets(project_id),
            self.members(project_id),
        )
        return search.search(
            q, scope, limit, runs=runs, definitions=definitions, graphs=graphs, datasets=datasets, members=members
        )

    async def onboarding(self, principal: Principal, project_id: str) -> dict[str, Any]:
        """Done: the caller can open a project besides the default one; this project has a dataset; it has a run.
        ``dismissed``: the caller skipped the first-run page (stored per user, ISS-0130)."""
        projects, datasets, runs = await asyncio.gather(
            get_identity_store().projects_for(principal),
            self.datasets(project_id),
            self._count("count_runs", project_id),
        )
        # Not in the gather: two stores migrating the same database at once would race in Alembic.
        preferences = get_preference_store()
        dismissed_at = await preferences.onboarding_dismissed_at(principal.subject)
        tour_completed_at = await preferences.tour_completed_at(principal.subject)
        own = any(p["id"] != DEFAULT_PROJECT for p in projects)
        return onboarding.checklist(own, bool(datasets), runs > 0, dismissed_at, tour_completed_at)

    async def dismiss_onboarding(self, principal: Principal, project_id: str) -> dict[str, Any]:
        """Remember that the caller skipped the first-run page; returns the checklist."""
        await get_preference_store().dismiss_onboarding(principal.subject)
        return await self.onboarding(principal, project_id)

    async def complete_tour(self, principal: Principal, project_id: str) -> dict[str, Any]:
        """Remember that the caller finished or skipped the product tour; returns the checklist."""
        await get_preference_store().complete_tour(principal.subject)
        return await self.onboarding(principal, project_id)
