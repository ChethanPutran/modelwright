"""'Register Machine…' (d21 "Compute"): a one-time join token and the command a new machine runs with it.

The token is shown once, in the command; the database keeps its hash and the machine's sealed signing key
(``registration_store``). The worker redeems it on its first heartbeat (``join``).
"""

from __future__ import annotations

import secrets
import shlex
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.core.pipeline.compute.cloud.base import JoinCommand
from backend.core.pipeline.compute.join import JOIN_TOKEN_ENV, seal_worker_key, token_hash, worker_key
from backend.core.pipeline.compute.registration_store import RegistrationStore
from backend.core.platform.config import settings
from backend.core.platform.logging_config import mask_url_credentials
from backend.core.tenancy.secrets.crypto import SecretKeyError

TOKEN_PREFIX = "mwj_"
TOKEN_TTL_MINUTES = 60
# The node agent (D23 §5.1): it runs the machine's workers; without a plan, one worker with every GPU.
WORKER_COMMAND = "python -m backend.core.pipeline.engine.orchestration.runner node-agent"


class RegistrationUnavailableError(RuntimeError):
    """Machines can join only when steps run on shared workers."""


def install_command() -> str:
    """Install the worker package into a fresh virtual environment, or "" when no package is configured."""
    package = settings.COMPUTE_WORKER_PACKAGE.strip()
    if not package:
        return ""
    return f"python3 -m venv mw-worker && . mw-worker/bin/activate && pip install {shlex.quote(package)}"


def worker_redis_url() -> str:
    """The Redis address a new machine joins with: ``COMPUTE_WORKER_REDIS_URL``, else the server's own ``REDIS_URL``."""
    return settings.COMPUTE_WORKER_REDIS_URL.strip() or settings.REDIS_URL


def _instructions(has_credentials: bool, has_package: bool, own_address: bool) -> str:
    where = (
        "Run the install command once on the new machine (no checkout needed), then the join command"
        if has_package
        else "Run this on the new machine from a checkout with the backend installed"
    )
    text = (
        f"{where}, within {TOKEN_TTL_MINUTES} minutes. The token works once. "
        + (
            "The command uses this server's own Redis address: replace the host if the new machine reaches Redis by "
            "another address (an administrator can set COMPUTE_WORKER_REDIS_URL for it). "
            if own_address
            else ""
        )
        + "The command starts the node agent, which runs the machine's workers; add -d to run it in the background, then add the machine under Compute > Nodes to choose its workers."
    )
    if settings.ARTIFACT_STORE != "local":
        env_file = "~/.modelwright/.env" if has_package else "backend/.env"
        text += (
            f" First copy the artifact store's settings of this server (ARTIFACT_STORE={settings.ARTIFACT_STORE} and its "
            f"address, bucket and keys) into {env_file} on the new machine, or its steps cannot read their inputs."
        )
    if has_credentials:
        text += " The Redis password is hidden (***): ask an administrator for it."
    return text


async def create_registration(
    store: RegistrationStore, created_by_id: str, reveal_credentials: bool = False
) -> dict[str, Any]:
    """A new token (stored as a hash): its ``registration_id`` and the MachineRegistration fields (command, expiry,
    instructions). ``reveal_credentials`` keeps the Redis password in the command, for a command the platform runs
    itself on a machine it provisions (``cloud/provisioning``); it is never shown to a user."""
    if settings.ORCHESTRATION_BACKEND != "shared_memory":
        raise RegistrationUnavailableError(
            "Machines join the shared worker queue, but steps run in the API process "
            "(set ORCHESTRATION_BACKEND=shared_memory and restart to use shared workers)"
        )
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    expires_at = datetime.now(UTC) + timedelta(minutes=TOKEN_TTL_MINUTES)
    registration_id = f"mr_{secrets.token_hex(8)}"
    try:
        sealed = seal_worker_key(registration_id, worker_key(token))
    except SecretKeyError as exc:
        raise RegistrationUnavailableError(f"The machine's key cannot be sealed: {exc}") from exc
    await store.add(registration_id, token_hash(token), created_by_id, expires_at, sealed)
    url = worker_redis_url()
    redis_url = url if reveal_credentials else mask_url_credentials(url)
    out: dict[str, Any] = {
        "registration_id": registration_id,
        "command": f"REDIS_URL={redis_url} {JOIN_TOKEN_ENV}={token} {WORKER_COMMAND}",
        "token_expires_at": expires_at,
        "install_command": install_command(),
        "instructions": _instructions(
            redis_url != url, bool(settings.COMPUTE_WORKER_PACKAGE.strip()), not settings.COMPUTE_WORKER_REDIS_URL.strip()
        ),
    }
    if reveal_credentials:  # the platform starts the agent itself: the secrets travel apart from the command
        out["join"] = JoinCommand(env={"REDIS_URL": redis_url, JOIN_TOKEN_ENV: token}, command=WORKER_COMMAND)
    return out
