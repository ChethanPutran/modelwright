"""Joining the shared worker queue with a one-time registration token (ISS-0083, ISS-0186, d21 "Compute").

Protocol, over the Redis the workers already share:

1. An admin creates a token (``registration.create_registration``); the database keeps its hash and the machine's
   signing key derived from it (``worker_key``: HMAC of a fixed label under the token), sealed with the platform key.
2. The worker starts with ``MW_JOIN_TOKEN`` and puts the token's hash in its heartbeat (``HEARTBEAT_KEY`` until it has a
   verdict, ``REGISTRATION_KEY`` for as long as it runs). It takes no task until it has a verdict.
3. The API's redeemer (``run_redeemer``) sees the hash, redeems it in the database (once, before expiry, unless
   revoked) and writes the verdict to the shared namespace ``compute-join`` under the hash, signed with the machine's
   key.
4. The worker checks the verdict: accepted with a valid signature, it starts taking tasks; refused, unsigned or not
   answered within ``JOIN_WAIT_SECONDS``, it stops with ``JoinRefusedError``.
5. The worker signs every task result with its key (``sign_result``). With ``COMPUTE_REQUIRE_REGISTRATION`` the API
   accepts only results whose signature checks against an active (redeemed, unrevoked) registration of the machine
   named in it (``verify_result``), and takes a step back from a worker whose heartbeat names no such registration.

The plain token never leaves the worker's environment and its key never travels, so a process that can write Redis
but does not hold a token can forge neither an "accepted" verdict nor a result. It can still read the task stream
(the step's settings and input paths), delete or reorder tasks, publish fake progress and forge refusals: those need
Redis ACLs (d17).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Protocol

from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from backend.core.pipeline.compute.registration_store import RegistrationStore, get_registration_store
from backend.core.platform.config import settings
from backend.core.tenancy.secrets.crypto import Sealed, SecretKeyError, seal, unseal

logger = logging.getLogger(__name__)

JOIN_TOKEN_ENV = "MW_JOIN_TOKEN"
HEARTBEAT_KEY = "join_token_sha256"
REGISTRATION_KEY = "registration_sha256"
ATTESTATION_KEY = "attestation"
SEALED_PROJECT = "compute"  # associated data of the sealed machine keys, with the registration id
_KEY_LABEL = b"modelwright-worker-key"
_FIELD_SEPARATOR = "\x1f"
NAMESPACE = "compute-join"
VERDICT_TTL_SECONDS = 3600
JOIN_WAIT_SECONDS = 120.0
JOIN_POLL_SECONDS = 1.0
REDEEM_EVERY_SECONDS = 2.0


class JoinRefusedError(RuntimeError):
    """The API refused the join token, or did not answer in time."""


class JoinStore(Protocol):
    """The part of ``SharedMemoryStore`` the join protocol uses."""

    async def list_worker_heartbeats(self) -> list[Any]: ...

    async def get_shared_value(self, namespace: str, key: str) -> Any | None: ...

    async def set_shared_value(self, namespace: str, key: str, value: Any, ttl_seconds: int | None = None) -> None: ...


def token_hash(token: str) -> str:
    """The stored form of a join token."""
    return "sha256:" + hashlib.sha256(token.encode()).hexdigest()


def worker_key(token: str) -> str:
    """The machine's signing key, derived from its join token (the worker and, from the sealed copy, the API)."""
    return hmac.new(token.encode(), _KEY_LABEL, hashlib.sha256).hexdigest()


def seal_worker_key(registration_id: str, key: str) -> dict[str, str]:
    sealed = seal(SEALED_PROJECT, registration_id, key)
    return {"value": sealed.value, "data_key": sealed.data_key, "key_id": sealed.key_id}


def unseal_worker_key(registration_id: str, sealed: dict[str, str]) -> str:
    return unseal(SEALED_PROJECT, registration_id, Sealed(**sealed))


def _sign(key: str, *fields: str) -> str:
    return hmac.new(key.encode(), _FIELD_SEPARATOR.join(fields).encode(), hashlib.sha256).hexdigest()


def _verdict_signature(key: str, hashed: str, accepted: bool, machine_id: str) -> str:
    return _sign(key, "verdict", hashed, "accepted" if accepted else "refused", machine_id)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sign_result(key: str, hashed: str, machine_id: str, task_id: str, result: dict[str, Any]) -> dict[str, str]:
    """Worker side: the attestation put next to a task result (``ATTESTATION_KEY``)."""
    signature = _sign(key, "result", task_id, machine_id, _canonical(result))
    return {"registration": hashed, "machine_id": machine_id, "signature": signature}


async def verify_result(registrations: RegistrationStore, task_id: str, output: dict[str, Any]) -> str | None:
    """API side: None when ``output`` (a task result with its attestation) was signed by an active registration of
    the machine it names, else why it is refused."""
    attestation = output.get(ATTESTATION_KEY)
    if not isinstance(attestation, dict):
        return "the result is not signed (the worker joined without a registration token)"
    hashed, machine_id = str(attestation.get("registration")), str(attestation.get("machine_id"))
    found = await registrations.active_key(hashed, machine_id)
    if found is None:
        return f"machine {machine_id} has no active registration (never registered, or revoked)"
    try:
        key = unseal_worker_key(*found)
    except SecretKeyError as exc:
        return f"the registration's key cannot be read: {exc}"
    result = {k: v for k, v in output.items() if k != ATTESTATION_KEY}
    expected = _sign(key, "result", task_id, machine_id, _canonical(result))
    if not hmac.compare_digest(expected, str(attestation.get("signature"))):
        return f"the result's signature does not match machine {machine_id}'s registration"
    return None


async def wait_for_verdict(
    store: JoinStore,
    hashed: str,
    key: str,
    wait_seconds: float = JOIN_WAIT_SECONDS,
    poll_seconds: float = JOIN_POLL_SECONDS,
) -> None:
    """Worker side: return once the API accepted the token with a verdict signed by this machine's ``key``; raise
    JoinRefusedError when refused, unsigned or not answered."""
    deadline = time.monotonic() + wait_seconds
    while True:
        verdict = await store.get_shared_value(NAMESPACE, hashed)
        if isinstance(verdict, dict):
            if not verdict.get("accepted"):
                raise JoinRefusedError(f"The API refused this machine's join token: {verdict.get('reason')}")
            expected = _verdict_signature(key, hashed, True, str(verdict.get("machine_id")))
            if not hmac.compare_digest(expected, str(verdict.get("signature"))):
                raise JoinRefusedError(
                    "The join verdict is not signed by the API for this token: something else wrote it to Redis"
                )
            logger.info("Join token accepted; this machine is registered as %s", verdict.get("machine_id"))
            return
        if time.monotonic() >= deadline:
            raise JoinRefusedError(
                f"No answer to the join token within {wait_seconds:.0f}s: is the API running with "
                "ORCHESTRATION_BACKEND=shared_memory on the same Redis?"
            )
        await asyncio.sleep(poll_seconds)


async def redeem_pending(store: JoinStore, registrations: RegistrationStore) -> int:
    """API side: redeem the join tokens in worker heartbeats that have no verdict yet; returns how many were decided."""
    decided = 0
    for beat in await store.list_worker_heartbeats():
        hashed = (beat.metadata or {}).get(HEARTBEAT_KEY)
        if not isinstance(hashed, str) or await store.get_shared_value(NAMESPACE, hashed) is not None:
            continue
        reason = await registrations.redeem(hashed, beat.machine_id)
        found = await registrations.sealed_key(hashed)
        if reason is None and found is None:
            reason = "this token has no machine key (created before signed verdicts); register the machine again"
        verdict: dict[str, Any] = {"accepted": reason is None, "reason": reason, "machine_id": beat.machine_id}
        if found is not None:
            try:
                key = unseal_worker_key(*found)
            except SecretKeyError as exc:
                logger.error("Cannot read the key of registration %s: %s", found[0], exc)
                verdict.update(accepted=False, reason="the registration's key cannot be read on the API")
            else:
                verdict["signature"] = _verdict_signature(key, hashed, bool(verdict["accepted"]), beat.machine_id)
        await store.set_shared_value(NAMESPACE, hashed, verdict, ttl_seconds=VERDICT_TTL_SECONDS)
        if verdict["accepted"]:
            logger.info("Machine %s joined the worker queue with a registration token", beat.machine_id)
        else:
            logger.warning("Refused the join token of machine %s: %s", beat.machine_id, verdict["reason"])
        decided += 1
    return decided


async def run_redeemer(orchestrator: Any) -> None:
    """Background task of the API in shared-memory mode: answer join tokens every REDEEM_EVERY_SECONDS."""
    if settings.ORCHESTRATION_BACKEND != "shared_memory":
        return
    while True:
        store = getattr(getattr(orchestrator, "node_dispatcher", None), "store", None)
        if store is not None:
            try:
                await redeem_pending(store, get_registration_store())
            except (RedisError, SQLAlchemyError, OSError) as exc:
                logger.error("Could not answer machine join tokens: %s", exc)
        await asyncio.sleep(REDEEM_EVERY_SECONDS)
