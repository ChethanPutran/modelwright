"""Multi-node steps (D23 §8.4, phase 5): one task per node of a gang, and how its ranks find each other.

The dispatcher sends the same step to K units on K nodes, each task carrying ``{"id", "rank", "size"}`` under
``GANG_PAYLOAD_KEY``. On the workers, rank 0 publishes the address and port the others reach it at
(``compute:gang:<id>`` in Redis); every rank then runs the step with ``num_nodes``, ``node_rank``, ``master_addr``
and ``master_port`` set (``core/engines/ml/training/distributed.py`` does the rest). Only rank 0's result counts.

Rank 0's address: ``MW_NODE_ADDRESS`` when the node sets it, else the address this machine uses to reach Redis (the
other nodes reach Redis too, so they share that network). Behind an SSH tunnel to Redis that address is a loopback one,
which only rank 0's own machine can reach: a rank on another machine refuses it at once (ISS-0719).
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import socket
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

GANG_PAYLOAD_KEY = "gang"
GANG_KEY = "compute:gang:{gang_id}"
ADDRESS_ENV = "MW_NODE_ADDRESS"
RENDEZVOUS_SECONDS = 600.0
POLL_SECONDS = 0.5
KEY_TTL_SECONDS = 24 * 3600
# The step settings a rank's position fills in (training's DistributedConfig).
RANK_FIELDS = ("num_nodes", "node_rank", "master_addr", "master_port")
# How a rank's task ends when its worker was lost (ISS-0712): a rank is never run again on its own, as its gang has
# gone; the dispatcher reads this error as a lost unit and places the whole gang again.
RANK_LOST_ERROR = "A rank of this multi-node step lost its worker"


def rank_lost(error: str | None) -> bool:
    """Whether a failed rank's ``error`` says its worker was lost (the gang is placed again, not failed)."""
    return bool(error) and str(error).startswith(RANK_LOST_ERROR)


class GangError(RuntimeError):
    """The ranks of a multi-node step could not meet."""


@dataclass(frozen=True)
class GangMember:
    gang_id: str
    rank: int
    size: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> GangMember | None:
        found = payload.get(GANG_PAYLOAD_KEY)
        if not isinstance(found, dict):
            return None
        return cls(str(found["id"]), int(found["rank"]), int(found["size"]))

    def payload(self) -> dict[str, Any]:
        return {"id": self.gang_id, "rank": self.rank, "size": self.size}


def node_address(redis_url: str) -> str:
    """The address other nodes reach this one at: ``MW_NODE_ADDRESS``, else the local end of a route to Redis."""
    configured = os.environ.get(ADDRESS_ENV, "").strip()
    if configured:
        return configured
    host = urlsplit(redis_url).hostname or "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((host, urlsplit(redis_url).port or 6379))  # UDP: no packet is sent
            return str(probe.getsockname()[0])
    except OSError as exc:
        logger.warning("Could not find this node's address towards %s (%s); using its host name", host, exc)
        return socket.gethostname()


def _is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:  # a host name
        return address == "localhost"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


async def rendezvous(
    redis: Any, member: GangMember, redis_url: str, timeout: float = RENDEZVOUS_SECONDS
) -> tuple[str, int]:
    """Rank 0 publishes where it listens; the others wait for it. Returns ``(master_addr, master_port)``."""
    key = GANG_KEY.format(gang_id=member.gang_id)
    if member.rank == 0:
        address, port = node_address(redis_url), free_port()
        await redis.set(key, json.dumps({"addr": address, "port": port, "host": socket.gethostname()}), ex=KEY_TTL_SECONDS)
        logger.info("Gang %s: rank 0 of %d listens at %s:%d", member.gang_id, member.size, address, port)
        return address, port
    waited = 0.0
    while waited < timeout:
        found = await redis.get(key)
        if found:
            data = json.loads(found)
            address, host = str(data["addr"]), data.get("host")
            if _is_loopback(address) and host is not None and host != socket.gethostname():
                raise GangError(
                    f"rank 0 runs on {host} and published the address {address}, which other machines cannot reach "
                    f"(its connection to Redis goes through a tunnel or stays on that machine); set {ADDRESS_ENV} on "
                    f"{host} to an address the other machines can reach"
                )
            return address, int(data["port"])
        await asyncio.sleep(POLL_SECONDS)
        waited += POLL_SECONDS
    raise GangError(f"rank {member.rank} of gang {member.gang_id} did not hear from rank 0 within {timeout:.0f} s")


def apply_rank(job: Any, member: GangMember, address: str, port: int) -> None:
    """Fill the rank's place into the step's settings (its job config and the node config it was built from)."""
    values = {"num_nodes": member.size, "node_rank": member.rank, "master_addr": address, "master_port": port}
    config = getattr(job, "config", None)
    for name, value in values.items():
        if isinstance(config, dict):
            config[name] = value
        elif config is not None and hasattr(config, name):
            setattr(config, name, value)
    meta = getattr(job, "metadata", None)
    if isinstance(meta, dict) and isinstance(meta.get("node_config"), dict):
        meta["node_config"].update(values)


async def forget(redis: Any, gang_id: str) -> None:
    try:
        await redis.delete(GANG_KEY.format(gang_id=gang_id))
    except Exception as exc:  # noqa: BLE001 - the key expires anyway
        logger.debug("Could not remove gang key %s: %s", gang_id, exc)
