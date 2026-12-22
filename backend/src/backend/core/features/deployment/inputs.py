"""Stored inputs of a deployment (D26 §5.4): the requests its model servers sampled, as daily JSONL files.

With ``store_inputs`` on, every replica keeps a bounded buffer of sampled requests (``serving/metrics.py`` ``Inputs``);
the metrics collector empties it once a minute (``GET /_inputs``, the routing token) and appends the lines to
``<project deployments folder>/inputs/<deployment id>/YYYY-MM-DD.jsonl``. Files older than the deployment's
``store_inputs_retention_days`` are deleted. The files are local to the platform host: the artifact store only
writes whole, immutable directories, so S3 copies are a later step (ISS-0549).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.core.engines.ml.serving.metrics import INPUTS_PATH, ROUTING_TOKEN_HEADER
from backend.core.features.deployment.deployer import deployment_root, get_deployer
from backend.core.features.deployment.deployments import ROUTING_TOKEN_SUFFIX, Deployments, secret_file
from backend.core.features.deployment.model_http import ModelServerUnreachableError

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 10.0
HTTP_OK = 200
_SAFE = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_")


def inputs_dir(project_id: str, deployment_id: str) -> Path:
    if not deployment_id or not set(deployment_id) <= _SAFE:
        raise ValueError(f"Not a deployment id: {deployment_id!r}")
    return deployment_root(project_id) / "inputs" / deployment_id


def append(project_id: str, deployment_id: str, records: list[dict[str, Any]]) -> int:
    """Append ``records`` to the daily file of their ``at`` (epoch seconds); returns how many were written."""
    folder = inputs_dir(project_id, deployment_id)
    by_day: dict[date, list[str]] = {}
    for record in records:
        day = datetime.fromtimestamp(float(record.get("at") or 0), UTC).date()
        by_day.setdefault(day, []).append(json.dumps(record, separators=(",", ":")))
    if by_day:
        folder.mkdir(parents=True, exist_ok=True)
    for day, lines in by_day.items():
        with (folder / f"{day.isoformat()}.jsonl").open("a", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
    return len(records)


def sweep(project_id: str, deployment_id: str, retention_days: int, now: datetime | None = None) -> list[str]:
    """Delete the daily files older than ``retention_days``; returns their names."""
    folder = inputs_dir(project_id, deployment_id)
    if not folder.is_dir():
        return []
    oldest = (now or datetime.now(UTC)).date() - timedelta(days=retention_days)
    removed = []
    for path in sorted(folder.glob("*.jsonl")):
        try:
            day = date.fromisoformat(path.stem)
        except ValueError:
            continue  # not one of ours
        if day < oldest:
            path.unlink()
            removed.append(path.name)
    return removed


def read(project_id: str, deployment_id: str, limit: int = 100) -> list[dict[str, Any]]:
    """The newest ``limit`` stored requests, newest first."""
    folder = inputs_dir(project_id, deployment_id)
    found: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.jsonl"), reverse=True) if folder.is_dir() else []:
        for line in reversed(path.read_text(encoding="utf-8").splitlines()):
            found.append(json.loads(line))
            if len(found) >= limit:
                return found
    return found


async def collect(deployments: Deployments, step: dict[str, Any]) -> int:
    """Take the sampled requests from every running replica of ``step`` and file them; returns how many."""
    token = secret_file(step, ROUTING_TOKEN_SUFFIX)
    if not token:
        return 0
    headers = {ROUTING_TOKEN_HEADER: token}
    taken: list[dict[str, Any]] = []
    for replica in await deployments.replicas(step) or []:
        try:
            answer = await asyncio.to_thread(
                get_deployer().call_model, replica, "GET", INPUTS_PATH, None, headers, TIMEOUT_SECONDS
            )
            if answer.status_code != HTTP_OK:
                logger.debug("%s answered %s to %s", replica.get("container"), answer.status_code, INPUTS_PATH)
                continue
            taken.extend(answer.json().get("items") or [])
        except (ModelServerUnreachableError, ValueError) as exc:  # ValueError: not JSON
            logger.debug("No stored inputs from %s: %s", replica.get("container"), exc)
    if not taken:
        return 0
    taken.sort(key=lambda record: record.get("at") or 0)
    return await asyncio.to_thread(append, str(step["project_id"]), str(step["job_id"]), taken)
