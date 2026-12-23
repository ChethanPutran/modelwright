"""The metrics collector: every minute, scrape each running model container and file the increments.

Design (d21 Monitoring, docs/design/d22 §3.4): the model servers keep cumulative counters and serve them on
``GET /metrics`` (``core/engines/ml/serving/metrics.py``); this collector pulls them. Pulling keeps the containers free of
platform credentials and addresses, survives missed scrapes (counters are cumulative) and needs no queue.

One tick (``collect_once``):

1. list the model containers (``Deployments.containers``; the deployer or the deploy runner) and the deployment steps
   of every project;
2. for each running container, fetch ``/metrics`` in a worker thread, take the increment since the last tick
   (``CounterTracker``) and add it to the minute bucket of (deployment, model version). A replica serves the deployment's
   registered version; a rollout candidate carries its version as a label. Forwards a replica could not deliver are
   booked as candidate errors;
   Kubernetes deployments whose manifests were applied are scraped pod by pod (``Deployments.kubernetes_pods``, needs
   the platform in the cluster); calls go through the deployer, so in Compose the deploy runner makes them (ISS-0165).
   The replicas' input bin counts and recent input vectors go into the deployment's ``drift.InputWindow``;
3. measure prediction and input drift every ``drift.EVERY_MINUTES`` (``drift.py``) and evaluate the alert rules
   (``alerts.py``);
4. run the ``after_tick`` hooks (the rollout controller), and once an hour drop buckets older than the retention.

Only the API process runs it (started in ``main.py``'s lifespan): one collector per platform (ISS-0166).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from backend.core.features.deployment.deployments import (
    CANDIDATE_ROLE,
    DeploymentNotFoundError,
    DeploymentRequestError,
    Deployments,
    api_key_for,
    is_applied,
    is_kubernetes,
)
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.monitoring import alerts, drift
from backend.core.features.monitoring.histogram import empty
from backend.core.features.monitoring.scrape import CounterTracker, ScrapeError, fetch_metrics
from backend.core.features.monitoring.store import MonitoringStore
from backend.core.features.registry.model_files import model_uri_of

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 60
RETENTION_DAYS = 30
RETENTION_EVERY = timedelta(hours=1)
REFERENCE_TTL = timedelta(minutes=10)

Hook = Callable[[datetime], Awaitable[None]]
Fetch = Callable[[dict[str, Any], str], dict[str, Any]]  # (container, API key) -> its /metrics document
# Called when a deployment turns unhealthy: (deployment step, model name or None, what is wrong).
UnhealthyHook = Callable[[dict[str, Any], str | None, str], Awaitable[None]]
SCRAPE_FAILURES_UNHEALTHY = 3  # consecutive failed scrapes of a running replica that make it "not responding"


def unhealthy_reason(step: dict[str, Any], containers: list[dict[str, Any]], not_responding: list[str]) -> str | None:
    """Why a Docker deployment's replicas are not all well, or None. ``containers`` are the deployment's (candidates
    of a rollout are not replicas); ``not_responding`` names running replicas that stopped answering scrapes."""
    desired = int((step.get("settings") or {}).get("replicas") or 1)
    running = [c for c in containers if c.get("role") != CANDIDATE_ROLE and c.get("status") == "running"]
    if not running:
        return f"No replica is running (0 of {desired})"
    if len(running) < desired:
        return f"Only {len(running)} of {desired} replicas are running"
    if not_responding:
        return f"{', '.join(sorted(not_responding))} did not answer metrics scrapes"
    return None


def minute_of(moment: datetime) -> datetime:
    """The start of the minute ``moment`` falls in (UTC)."""
    return moment.astimezone(UTC).replace(second=0, microsecond=0)


class MetricsCollector:
    """Scrapes model containers into ``deployment_metric_buckets``; also drives drift, alerts and the hooks."""

    def __init__(
        self,
        deployments: Deployments,
        reports: EvaluationReports,
        store: MonitoringStore,
        fetch: Fetch = fetch_metrics,
        interval_seconds: float = INTERVAL_SECONDS,
        after_tick: list[Hook] | None = None,
        on_unhealthy: UnhealthyHook | None = None,
    ) -> None:
        self.on_unhealthy = on_unhealthy
        self._unhealthy: set[str] = set()
        self._scrape_failures: dict[str, int] = {}
        self._swept: dict[str, datetime] = {}  # deployment id -> when its stored inputs were last swept
        self.deployments = deployments
        self.reports = reports
        self.store = store
        self.fetch = fetch
        self.interval_seconds = interval_seconds
        self.after_tick = after_tick or []
        self.tracker = CounterTracker(fresh_seconds=2 * interval_seconds)
        self._restart_counts: dict[str, int] = {}
        self._drift_measured: dict[str, datetime] = {}
        self._references: dict[tuple[str, str], tuple[datetime, dict[str, Any] | None]] = {}
        self._input_references: dict[str, tuple[datetime, dict[str, Any] | None]] = {}
        self._inputs: dict[str, drift.InputWindow] = {}
        self._retention_done: datetime | None = None

    async def reference(self, project_id: str, model_uri: str, now: datetime) -> dict[str, Any] | None:
        """The drift reference of a model (cached for a few minutes: finding it reads report files)."""
        cached = self._references.get((project_id, model_uri))
        if cached and now - cached[0] < REFERENCE_TTL:
            return cached[1]
        found = await drift.reference(self.reports, project_id, model_uri)
        self._references[(project_id, model_uri)] = (now, found)
        return found

    async def input_reference(self, model_uri: str, now: datetime) -> dict[str, Any] | None:
        """The training input reference of a model (cached for a few minutes: it is a file in the model folder)."""
        cached = self._input_references.get(model_uri)
        if cached and now - cached[0] < REFERENCE_TTL:
            return cached[1]
        found = await asyncio.to_thread(drift.input_reference, model_uri)
        self._input_references[model_uri] = (now, found)
        return found

    async def collect_once(self, now: datetime | None = None) -> None:
        """One tick: scrape, file, measure drift, evaluate alerts, run the hooks."""
        now = now or datetime.now(UTC)
        containers = await self.deployments.containers()
        live: set[str] = set()
        for step in await self.deployments.steps(None):
            if not step.get("project_id"):
                continue
            if is_kubernetes(step):
                mine = await self.deployments.kubernetes_pods(step) if is_applied(step) else None
            else:
                mine = containers.get(str(step["job_id"])) if containers is not None else None
            if not mine:
                continue
            restarted = await self._collect_deployment(step, mine, now, live)
            if restarted:
                await self._give_keys_again(step)
            await self._file_inputs(step, now)
            await self._watch(step, now, restarted)
            if not is_kubernetes(step):
                await self._check_health(step, mine)
        self.tracker.keep_only(live)
        for hook in self.after_tick:
            try:
                await hook(now)
            except (SQLAlchemyError, OSError, RuntimeError, ValueError) as exc:
                logger.error("Monitoring hook %s failed: %s", getattr(hook, "__qualname__", hook), exc)
        if self._retention_done is None or now - self._retention_done >= RETENTION_EVERY:
            await self.store.delete_buckets_before(now - timedelta(days=RETENTION_DAYS))
            self._retention_done = now

    async def _collect_deployment(
        self, step: dict[str, Any], containers: list[dict[str, Any]], now: datetime, live: set[str]
    ) -> list[str]:
        """Scrape one deployment's containers; returns the containers Docker restarted since the last tick."""
        deployment_id = str(step["job_id"])
        _, version = await self.deployments.served_version(str(step["project_id"]), step)
        try:
            key = api_key_for(step)
        except DeploymentRequestError as exc:
            logger.warning("Cannot scrape deployment %s: %s", deployment_id, exc)
            return []
        running = [c for c in containers if c.get("status") == "running"]
        candidates = {c.get("model_version") for c in running if c.get("role") == CANDIDATE_ROLE}
        restarted: list[str] = []
        unreachable_forwards = 0
        minute = minute_of(now)
        window = self._inputs.setdefault(deployment_id, drift.InputWindow())
        window.keep_containers({str(c["container"]) for c in running if c.get("role") != CANDIDATE_ROLE})
        for container in running:
            name = str(container["container"])
            live.add(name)
            count = int(container.get("restart_count") or 0)
            if count > self._restart_counts.get(name, count):
                restarted.append(name)
            self._restart_counts[name] = count
            try:
                snapshot = await asyncio.to_thread(self.fetch, container, key)
            except ScrapeError as exc:
                logger.debug("No metrics from %s: %s", name, exc)
                self._scrape_failures[name] = self._scrape_failures.get(name, 0) + 1
                continue
            self._scrape_failures.pop(name, None)
            await self._note_key_use(snapshot, deployment_id)
            replica = container.get("role") != CANDIDATE_ROLE
            if replica and isinstance(snapshot.get("input_sample"), list):
                window.set_sample(name, snapshot["input_sample"])
            inc = self.tracker.increment(name, snapshot, now.timestamp())
            if inc is None:
                continue
            if replica and inc["input_hist"]:
                window.add(minute, inc["input_hist"])
            unreachable_forwards += inc["forward_errors"]
            served = container.get("model_version") if container.get("role") == CANDIDATE_ROLE else version
            if inc["requests"] or inc["class_counts"]:
                await self.store.add_to_bucket(
                    deployment_id,
                    served,
                    minute,
                    inc["requests"],
                    inc["errors"],
                    inc["latency_hist"],
                    inc["class_counts"],
                )
        if unreachable_forwards and len(candidates) == 1:
            (candidate,) = candidates
            await self.store.add_to_bucket(
                deployment_id, candidate, minute, unreachable_forwards, unreachable_forwards, empty(), {}
            )
        return restarted

    async def _note_key_use(self, snapshot: dict[str, Any], deployment_id: str) -> None:
        """Record when each per-user key was last seen (the servers count them in ``/metrics``, D26 §5.2)."""
        from backend.core.features.deployment.keys import get_key_store

        for key_id, used in (snapshot.get("keys") or {}).items():
            seen = (used or {}).get("last_used_at")
            if key_id == "deployment" or not seen:
                continue
            try:
                await get_key_store().note_use(str(key_id), datetime.fromtimestamp(float(seen), UTC))
            except (SQLAlchemyError, ValueError, OSError) as exc:
                logger.warning("Could not record the use of key %s of %s: %s", key_id, deployment_id, exc)

    async def _file_inputs(self, step: dict[str, Any], now: datetime) -> None:
        """Take the requests the replicas sampled (``store_inputs``) into the deployment's daily files, and once an
        hour delete the files past the retention."""
        from backend.core.features.deployment import inputs

        wanted = step.get("settings") or {}
        if not wanted.get("store_inputs"):
            return
        project_id, deployment_id = str(step["project_id"]), str(step["job_id"])
        try:
            await inputs.collect(self.deployments, step)
            if now - self._swept.get(deployment_id, datetime.min.replace(tzinfo=UTC)) >= timedelta(hours=1):
                self._swept[deployment_id] = now
                days = int(wanted.get("store_inputs_retention_days") or 30)
                await asyncio.to_thread(inputs.sweep, project_id, deployment_id, days, now)
        except (OSError, ValueError, DeploymentRequestError) as exc:
            logger.warning("Could not file the stored inputs of deployment %s: %s", deployment_id, exc)

    async def _give_keys_again(self, step: dict[str, Any]) -> None:
        """A container Docker restarted starts from its deploy-time policy, which has no per-user keys and not the
        serving settings changed since (ISS-0552): push them."""
        from backend.core.features.deployment.deployments import push_policy
        from backend.core.features.deployment.keys import get_key_store

        project_id, deployment_id = str(step["project_id"]), str(step["job_id"])
        try:
            keys = await get_key_store().policy_keys(project_id, deployment_id)
            if keys or step.get("policy_changed"):
                await push_policy(self.deployments, project_id, deployment_id, keys)
        except (DeploymentRequestError, DeploymentNotFoundError, SQLAlchemyError) as exc:
            logger.warning("Could not give deployment %s its keys after a restart: %s", deployment_id, exc)

    async def _check_health(self, step: dict[str, Any], containers: list[dict[str, Any]]) -> None:
        """Tell the deployment's people once when it turns unhealthy (and again only after it recovered)."""
        deployment_id = str(step["job_id"])
        silent = [
            str(c["container"])
            for c in containers
            if self._scrape_failures.get(str(c["container"]), 0) >= SCRAPE_FAILURES_UNHEALTHY
            and c.get("status") == "running"
            and c.get("role") != CANDIDATE_ROLE
        ]
        reason = unhealthy_reason(step, containers, silent)
        if reason is None:
            self._unhealthy.discard(deployment_id)
            return
        if deployment_id in self._unhealthy or self.on_unhealthy is None:
            return
        self._unhealthy.add(deployment_id)
        name, _ = await self.deployments.served_version(str(step["project_id"]), step)
        logger.warning("Deployment %s is unhealthy: %s", deployment_id, reason)
        await self.on_unhealthy(step, name, reason)

    async def _watch(self, step: dict[str, Any], now: datetime, restarted: list[str]) -> None:
        """Drift (every few minutes) and alert rules of one deployment."""
        deployment_id, project_id = str(step["job_id"]), str(step["project_id"])
        last = self._drift_measured.get(deployment_id)
        if last is None or now - last >= timedelta(minutes=drift.EVERY_MINUTES):
            model_uri = model_uri_of(step)
            ref = await self.reference(project_id, model_uri, now)
            measured = ref is not None and await drift.measure(self.store, deployment_id, ref, now) is not None
            inputs_ref = await self.input_reference(model_uri, now)
            window = self._inputs.get(deployment_id)
            if inputs_ref is not None and window is not None:
                measured = (
                    bool(await drift.measure_inputs(self.store, deployment_id, inputs_ref, window, now)) or measured
                )
            if measured:
                self._drift_measured[deployment_id] = now
        await alerts.evaluate(self.store, project_id, deployment_id, now, restarted)


async def run_collector(build: Callable[[], MetricsCollector | None]) -> None:
    """Background task (``main.py``): a tick every interval until cancelled; a failed tick is logged and skipped.

    ``build`` returns the collector, or None while the run store is not available (then it is asked again)."""
    collector: MetricsCollector | None = None
    while True:
        collector = collector or build()
        if collector is not None:
            try:
                await collector.collect_once()
            except (SQLAlchemyError, OSError, RuntimeError, ValueError) as exc:
                logger.error("Metrics collection failed: %s", exc)
        await asyncio.sleep(collector.interval_seconds if collector else INTERVAL_SECONDS)
