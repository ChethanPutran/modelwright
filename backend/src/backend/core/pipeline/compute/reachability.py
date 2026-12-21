"""Reachability check (D23 §6.5, A7): can a node reach what a step needs before any step runs there?

Three checks, each a ``ReachabilityCheck``: Redis answers (and its address is not public), the artifact store takes a
small file and gives it back, and, when nodes other than the API host run steps, the outputs travel through ``s3``
(with ``ARTIFACT_STORE=local`` a step on another machine cannot find its inputs). The API runs them for itself
(``POST /compute/machines/reachability``); the node agent runs the first two from its machine when it starts and
reports them in its heartbeat, so the Compute page shows what the node itself sees.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel

from backend.core.platform.storage.artifact_store import ArtifactStore, ArtifactStoreError, S3ArtifactStore

logger = logging.getLogger(__name__)

CHECK_TIMEOUT_SECONDS = 5.0
PROBE_PREFIX = "reachability"
_PROBE_TEXT = "modelwright reachability probe"


class ReachabilityCheck(BaseModel):
    name: str
    ok: bool
    detail: str
    warning: bool = False


def _public_addresses(host: str) -> list[str]:
    """The public (globally routable) addresses ``host`` resolves to; empty when it does not resolve."""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return []
    found = []
    for info in infos:
        address = str(info[4][0]).split("%", 1)[0]
        try:
            if ipaddress.ip_address(address).is_global:
                found.append(address)
        except ValueError:
            continue
    return sorted(set(found))


async def check_redis(url: str, redis: Any = None) -> list[ReachabilityCheck]:
    """Redis answers a ping, and a warning when its address is public (D23 §13: never expose Redis)."""
    checks: list[ReachabilityCheck] = []
    client = redis
    try:
        if client is None:
            from redis.asyncio import Redis

            client = Redis.from_url(url, socket_connect_timeout=CHECK_TIMEOUT_SECONDS)
        await asyncio.wait_for(client.ping(), timeout=CHECK_TIMEOUT_SECONDS)
        checks.append(ReachabilityCheck(name="redis", ok=True, detail="Redis answers"))
    except (OSError, ConnectionError, TimeoutError) as exc:
        checks.append(ReachabilityCheck(name="redis", ok=False, detail=f"Redis does not answer: {exc}"))
    except Exception as exc:  # noqa: BLE001 - redis raises its own error types; any of them means unreachable
        checks.append(ReachabilityCheck(name="redis", ok=False, detail=f"Redis does not answer: {exc}"))
    finally:
        if redis is None and client is not None:
            await client.aclose()
    host = urlsplit(url).hostname or ""
    public = await asyncio.to_thread(_public_addresses, host) if host else []
    if public:
        checks.append(
            ReachabilityCheck(
                name="redis_exposure",
                ok=False,
                warning=True,
                detail=f"Redis is on a public address ({', '.join(public)}); reach it over a VPN instead",
            )
        )
    return checks


def check_artifact_store(store: ArtifactStore, scratch: Path) -> ReachabilityCheck:
    """Store a small file and read it back (for ``local``: the runtime folder takes a write)."""
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        probe = Path(tmp) / "probe.txt"
        try:
            probe.write_text(_PROBE_TEXT, encoding="utf-8")
            prefix = f"{PROBE_PREFIX}/{uuid.uuid4().hex}"
            uri = store.put(probe, prefix)
            back = store.open_local(uri)
            text = (back if back.is_file() else back / probe.name).read_text(encoding="utf-8")
        except (OSError, ArtifactStoreError) as exc:
            return ReachabilityCheck(name="artifact_store", ok=False, detail=f"The artifact store failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - boto3 raises botocore errors; any of them is a failed check
            return ReachabilityCheck(name="artifact_store", ok=False, detail=f"The artifact store failed: {exc}")
        if isinstance(store, S3ArtifactStore):
            _remove_probe(store, prefix)
    if text != _PROBE_TEXT:
        return ReachabilityCheck(name="artifact_store", ok=False, detail="The artifact store returned other content")
    kind = "s3" if isinstance(store, S3ArtifactStore) else "local"
    return ReachabilityCheck(name="artifact_store", ok=True, detail=f"The artifact store ({kind}) stores and reads")


def _remove_probe(store: S3ArtifactStore, prefix: str) -> None:
    try:
        listed = store.client.list_objects_v2(Bucket=store.bucket, Prefix=prefix)
        for item in listed.get("Contents", []):
            store.client.delete_object(Bucket=store.bucket, Key=item["Key"])
    except Exception as exc:  # noqa: BLE001 - a probe left behind is harmless; the check itself passed
        logger.warning("Could not remove the reachability probe %s: %s", prefix, exc)


def check_shared_data(artifact_store: str, remote_nodes: list[str]) -> ReachabilityCheck:
    """With nodes other than the API host, outputs must go through ``s3`` (D23 §8.5)."""
    if not remote_nodes:
        return ReachabilityCheck(name="shared_data", ok=True, detail="Every step runs on this machine")
    if artifact_store == "s3":
        return ReachabilityCheck(name="shared_data", ok=True, detail="Step outputs travel through the artifact store")
    return ReachabilityCheck(
        name="shared_data",
        ok=False,
        warning=True,
        detail=(
            f"Nodes {', '.join(remote_nodes)} run steps but ARTIFACT_STORE is {artifact_store!r}: a step there cannot "
            "find its inputs unless every machine shares the runtime folder; set ARTIFACT_STORE=s3"
        ),
    )


async def node_checks(redis_url: str, store: ArtifactStore, scratch: Path) -> list[ReachabilityCheck]:
    """What a node checks from its own machine (the agent, at start)."""
    checks = await check_redis(redis_url)
    checks.append(await asyncio.to_thread(check_artifact_store, store, scratch))
    return checks
