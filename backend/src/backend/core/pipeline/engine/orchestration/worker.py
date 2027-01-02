"""Worker runtime for shared-memory orchestration."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import socket
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import TypeAdapter

from backend.core.pipeline.compute.join import (
    ATTESTATION_KEY,
    REGISTRATION_KEY,
    JoinRefusedError,
    sign_result,
    token_hash,
    wait_for_verdict,
    worker_key,
)
from backend.core.pipeline.compute.join import HEARTBEAT_KEY as JOIN_HEARTBEAT_KEY
from backend.core.platform.config import settings

from .gang import RANK_LOST_ERROR, GangMember
from .models import TERMINAL_STATES, OrchestrationEvent, OrchestrationTask, TaskState, WorkerHeartbeat
from .shared_memory import SharedMemoryStore

logger = logging.getLogger(__name__)

# How often a worker re-reads its hardware and usage for the heartbeat (heartbeats themselves are more frequent).
HEARTBEAT_SNAPSHOT_SECONDS = 30.0

_RESULT: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])

TaskHandler = Callable[[OrchestrationTask], Awaitable[dict[str, Any]] | dict[str, Any]]


def default_worker_id() -> str:
    """``<host>-<short uuid>``: unique on the host, so several workers on one machine do not share a consumer (D23)."""
    return f"{socket.gethostname()}-{uuid4().hex[:6]}"


def can_deploy() -> bool:
    """Whether this worker can run a Deployment step: through a deploy runner, or Docker on its own machine."""
    if settings.DEPLOY_RUNNER_URL or os.environ.get("DOCKER_HOST"):
        return True
    return os.access("/var/run/docker.sock", os.R_OK | os.W_OK)


class SharedMemoryWorker:
    """Consumes Redis stream tasks and executes them with lease recovery."""

    def __init__(
        self,
        store: SharedMemoryStore | None = None,
        worker_id: str | None = None,
        machine_id: str | None = None,
        heartbeat_interval_seconds: int = 5,
        lease_timeout_seconds: int = 30,
        join_token: str | None = None,
        pools: list[str] | None = None,
        gpus: list[int] | None = None,
        unit_id: str | None = None,
    ) -> None:
        self.store = store or SharedMemoryStore()
        self.worker_id = worker_id or default_worker_id()
        self.machine_id = machine_id or socket.gethostname()
        # What this worker reports about itself (D23): the job pools it accepts, the GPUs it was pinned to (None = all
        # the machine's) and the compute unit it runs as when a node agent started it.
        self.pools = list(pools) if pools else []
        self.gpus = list(gpus) if gpus is not None else None
        self.unit_id = unit_id
        if unit_id:  # a unit's worker takes only the steps the Placer sent to its unit (D23 §8.2)
            self.store.use_unit_stream(unit_id)
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.lease_timeout_seconds = lease_timeout_seconds
        self._running = False
        self._handlers: dict[str, TaskHandler] = {}
        self._active_tasks = 0
        # Hash of the one-time registration token, sent in heartbeats until the API accepts it, and the key this
        # machine signs its verdict check and results with (core/pipeline/compute/join).
        self._join_hash = token_hash(join_token) if join_token else None
        self._registration = self._join_hash
        self._key = worker_key(join_token) if join_token else None

    def register_handler(self, name: str, handler: TaskHandler) -> None:
        self._handlers[name] = handler

    async def start(self) -> None:
        if settings.COMPUTE_REQUIRE_REGISTRATION and self._key is None:
            raise JoinRefusedError(
                "This platform requires registered machines (COMPUTE_REQUIRE_REGISTRATION): start the worker with "
                "the MW_JOIN_TOKEN from Compute > Register Machine"
            )
        await self.store.ping()
        await self.store.ensure_consumer_group()
        self._running = True
        heartbeat_task = asyncio.create_task(self._heartbeat_loop(), name=f"heartbeat-{self.worker_id}")
        try:
            if self._join_hash is not None and self._key is not None:
                await wait_for_verdict(self.store, self._join_hash, self._key)
                self._join_hash = None
            while self._running:
                reclaimed = await self.store.claim_stale_tasks(self.worker_id, self.lease_timeout_seconds * 1000)
                if reclaimed:
                    await self._process_messages(reclaimed)

                messages = await self.store.read_tasks(self.worker_id, count=1, block_ms=self.heartbeat_interval_seconds * 1000)
                if messages:
                    await self._process_messages(messages)
        except asyncio.CancelledError:
            raise
        finally:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
            await self.store.close()

    async def stop(self) -> None:
        self._running = False

    async def _heartbeat_loop(self) -> None:
        from backend.core.pipeline.compute.hardware import snapshot

        machine: dict[str, Any] = {}
        read_at = 0.0
        while self._running:
            now = time.monotonic()
            if not read_at or now - read_at >= HEARTBEAT_SNAPSHOT_SECONDS:
                read_at = now
                try:  # hardware and usage for the Compute screen (d21); a heartbeat without them is still one
                    machine = await asyncio.to_thread(snapshot, False)
                except (OSError, RuntimeError) as exc:
                    logger.warning("Could not read this machine's hardware for the heartbeat: %s", exc)
            metadata: dict[str, Any] = {"consumer_group": self.store.consumer_group, **machine, **self._identity()}
            if self._join_hash is not None:
                metadata[JOIN_HEARTBEAT_KEY] = self._join_hash
            if self._registration is not None:
                metadata[REGISTRATION_KEY] = self._registration
            heartbeat = WorkerHeartbeat(
                worker_id=self.worker_id,
                machine_id=self.machine_id,
                active_tasks=self._active_tasks,
                capacity=1,
                last_seen=datetime.now(UTC),
                metadata=metadata,
            )
            try:
                await self.store.write_heartbeat(heartbeat)
            except Exception:
                logger.exception("Failed to write worker heartbeat for %s", self.worker_id)
            await asyncio.sleep(self.heartbeat_interval_seconds)

    def _identity(self) -> dict[str, Any]:
        identity: dict[str, Any] = {"deploys": can_deploy()}
        if self.pools:
            identity["pools"] = self.pools
        if self.gpus is not None:
            identity["pinned_gpus"] = self.gpus
        if self.unit_id:
            identity["unit_id"] = self.unit_id
        return identity

    async def _process_messages(self, messages: list[tuple[str, dict[str, str]]]) -> None:
        for message_id, payload in messages:
            payload = payload or {}
            task_payload = payload.get("task") or payload.get("value")
            if not task_payload:
                await self.store.acknowledge_task(message_id)
                continue

            task = OrchestrationTask.model_validate_json(task_payload)

            # The stored record is the source of truth: the task may have been
            # cancelled while queued, or finished by a worker that crashed
            # before acknowledging the message.
            stored = await self.store.load_task(task.task_id)
            # A message is written together with its record (ISS-0710): without one, the task finished long ago.
            if stored is None or stored.state in TERMINAL_STATES:
                await self.store.acknowledge_task(message_id)
                continue
            task = stored
            taken_from: str | None = stored.lease_token  # of the attempt this one replaces (ISS-0705)
            from backend.core.pipeline.engine.crash_resume import LOST_WORKER_KEY

            moved = task.payload.pop(LOST_WORKER_KEY, False)  # replaces the task of a lost unit (ISS-0717)
            interrupted = moved or stored.state in (TaskState.LEASED, TaskState.RUNNING)
            if interrupted and not await self._after_crash(message_id, task):
                continue

            await self._run_task(message_id, task, taken_from)

    async def _after_crash(self, message_id: str, task: OrchestrationTask) -> bool:
        """A task still leased or running, or replacing a lost unit's, was left by a worker that died: plan its resume (core/pipeline/engine/
        crash_resume). False when it was failed because it lost too many workers."""
        from backend.core.pipeline.engine.crash_resume import plan_crash_resume

        member = GangMember.from_payload(task.payload)
        if member is not None:
            # A rank alone cannot rejoin its gang, whose other ranks stopped or wait in a collective: give it up so the
            # dispatcher places the whole gang again at once (ISS-0712).
            reason = f"{RANK_LOST_ERROR} (rank {member.rank} of {member.size}); the step is placed again as a whole"
            await self.store.record_event(
                OrchestrationEvent(
                    event_type="task_crash_gave_up",
                    task_id=task.task_id,
                    worker_id=self.worker_id,
                    data={"task_id": str(task.task_id), "action": "give_up", "gang": member.payload()},
                )
            )
            task.mark_failed(reason)
            if await self.store.write_if_owner(task, task.lease_token):
                await self.store.acknowledge_task(message_id)
            return False
        plan = plan_crash_resume(task.payload)
        if plan is None:
            return True
        event = "task_crash_resumed" if plan.action != "give_up" else "task_crash_gave_up"
        await self.store.record_event(
            OrchestrationEvent(
                event_type=event,
                task_id=task.task_id,
                worker_id=self.worker_id,
                data={"task_id": str(task.task_id), "attempt": plan.attempt, "action": plan.action,
                      "resume_from": plan.resume_from},
            )
        )
        if plan.action == "give_up":
            task.mark_failed(plan.reason)
            # Unless the worker thought dead wrote its own result meanwhile (the check refuses the write then).
            if await self.store.write_if_owner(task, task.lease_token):
                await self.store.acknowledge_task(message_id)
            return False
        return True  # the plan's payload is stored when this worker takes the task on (_run_task)

    async def _run_task(self, message_id: str, task: OrchestrationTask, taken_from: str | None = None) -> None:
        """Take the task on with a new lease token and run it. ``taken_from`` is the token its record held when this
        worker read it: if the record changed since (another worker took it, or it was finished or cancelled), this
        worker leaves it alone (ISS-0705)."""
        task.lease_token = uuid4().hex
        task.mark_running(self.worker_id)
        if not await self.store.write_if_owner(task, taken_from):
            logger.info("Task %s was taken, finished or cancelled meanwhile; this worker leaves it", task.task_id)
            return
        self._active_tasks += 1

        cancel_requested = asyncio.Event()
        lost = asyncio.Event()  # set when another worker holds the task now, or the lease could not be kept
        handler_task: asyncio.Task[Any] | None = None
        lease_task: asyncio.Task[None] | None = None
        try:
            handler = self._handlers.get(task.name) or self._handlers.get(task.payload.get("handler", ""))
            if handler is None:
                raise LookupError(f"No handler registered for task '{task.name}'")

            handler_task = asyncio.create_task(self._call_handler(handler, task))
            lease_task = asyncio.create_task(
                self._keep_lease(message_id, task, handler_task, cancel_requested, lost)
            )
            result = await handler_task
            if not isinstance(result, dict):
                result = {"value": result}

            task.mark_succeeded(self._signed(task, result))
            if not await self._write_owned(task):
                return
            await self.store.record_event(
                OrchestrationEvent(
                    event_type="task_succeeded",
                    task_id=task.task_id,
                    worker_id=self.worker_id,
                    data={"task_id": str(task.task_id), "result_keys": list(result.keys())},
                )
            )
            await self.store.acknowledge_task(message_id)
        except asyncio.CancelledError:
            if lost.is_set():
                # Not acknowledged: the message now belongs to the worker that holds the task, or to whichever
                # worker (this one included) reclaims it once its lease has run out.
                logger.warning("Task %s stopped on this worker: it no longer holds the task", task.task_id)
                return
            if not cancel_requested.is_set():
                # The worker itself is shutting down: leave the message
                # unacknowledged so another worker reclaims it.
                raise
            logger.info("Task %s was cancelled while running", task.task_id)
            await self.store.acknowledge_task(message_id)
        except Exception as exc:  # the step failed: record it on the task (retry or fail), never crash the worker
            logger.warning("Task %s failed: %s", task.task_id, exc, exc_info=True)
            task.mark_failed(str(exc))
            partial = getattr(exc, "partial_result", None)
            if isinstance(partial, dict):  # what the step recorded before failing (e.g. where it ran)
                task.result = self._signed(task, partial)
            if task.should_retry():
                if not await self.store.schedule_retry(task):
                    self._log_dropped(task)
                    return
            else:
                if not await self._write_owned(task):
                    return
                await self.store.record_event(
                    OrchestrationEvent(
                        event_type="task_failed",
                        task_id=task.task_id,
                        worker_id=self.worker_id,
                        data={"task_id": str(task.task_id), "error": str(exc)},
                    )
                )
            await self.store.acknowledge_task(message_id)
        finally:
            if lease_task is not None:
                lease_task.cancel()
                try:
                    await lease_task
                except asyncio.CancelledError:
                    pass
            if handler_task is not None and not handler_task.done():
                handler_task.cancel()
            self._active_tasks = max(0, self._active_tasks - 1)

    async def _write_owned(self, task: OrchestrationTask) -> bool:
        """Write this worker's outcome of the task, unless another worker took it over or it was cancelled meanwhile.
        On False nothing is written and the message is left unacknowledged: it belongs to the task's holder now."""
        if await self.store.write_if_owner(task, task.lease_token):
            return True
        self._log_dropped(task)
        return False

    def _log_dropped(self, task: OrchestrationTask) -> None:
        logger.warning(
            "Task %s: dropped this worker's outcome (%s): the task was taken over by another worker, finished or "
            "cancelled while this worker ran it",
            task.task_id, task.state.value,
        )

    def _signed(self, task: OrchestrationTask, result: dict[str, Any]) -> dict[str, Any]:
        """``result`` with this machine's attestation when it joined with a token (the API checks it)."""
        if self._key is None or self._registration is None:
            return result
        # Signed as the API will read it back from Redis (the JSON of the task: inf and NaN become null).
        stored = _RESULT.validate_json(_RESULT.dump_json(result))
        attestation = sign_result(self._key, self._registration, self.machine_id, str(task.task_id), stored)
        return {**stored, ATTESTATION_KEY: attestation}

    @staticmethod
    async def _call_handler(handler: TaskHandler, task: OrchestrationTask) -> Any:
        output = handler(task)
        return await output if inspect.isawaitable(output) else output

    async def _keep_lease(
        self,
        message_id: str,
        task: OrchestrationTask,
        handler_task: asyncio.Task[Any],
        cancel_requested: asyncio.Event,
        lost: asyncio.Event,
    ) -> None:
        """
        Renew the stream lease while the handler runs, so long jobs are not reclaimed by other workers. Stop the
        handler when the task is cancelled, when another worker holds it now, or when the lease could not be renewed
        for a whole lease period: other workers may reclaim it then, and two copies of one step would write the same
        outputs (ISS-0705).
        """
        interval = max(1.0, self.lease_timeout_seconds / 3)
        renewed_at = time.monotonic()
        while not handler_task.done():
            await asyncio.sleep(interval)
            try:
                # Checked before renewing: renewing takes the message back from a worker that reclaimed it.
                current = await self.store.load_task(task.task_id)
                if current is not None and current.state == TaskState.CANCELLED:
                    cancel_requested.set()
                    handler_task.cancel()
                    return
                if current is not None and current.lease_token != task.lease_token:
                    logger.warning("Task %s is held by worker %s now; stopping it here",
                                   task.task_id, current.assigned_worker)
                    lost.set()
                    handler_task.cancel()
                    return
                await self.store.renew_lease(self.worker_id, message_id)
                renewed_at = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Failed to renew lease for task %s", task.task_id)
                if time.monotonic() - renewed_at >= self.lease_timeout_seconds:
                    logger.warning("Task %s: lease not renewed for %ss; stopping it here, another worker may take it",
                                   task.task_id, self.lease_timeout_seconds)
                    lost.set()
                    handler_task.cancel()
                    return
