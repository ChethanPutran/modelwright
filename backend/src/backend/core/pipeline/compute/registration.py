"""'Register Machine…' (d21 "Compute"): a one-time join token and the command a new machine runs with it.

The token is shown once, in the command; the database keeps its hash and the machine's sealed signing key
(``registration_store``). The worker redeems it on its first heartbeat (``join``).
"""

from __future__ import annotations

import secrets
import shlex
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.core.pipeline.compute.join import JOIN_TOKEN_ENV, seal_worker_key, token_hash, worker_key
from backend.core.pipeline.compute.registration_store import RegistrationStore
from backend.core.platform.config import settings
from backend.core.platform.settings_catalog import mask_url_credentials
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


def _instructions(has_credentials: bool, has_package: bool) -> str:
    where = (
        "Run the install command once on the new machine (no checkout needed), then the join command"
        if has_package
        else "Run this on the new machine from a checkout with the backend installed"
    )
    text = (
        f"{where}, within {TOKEN_TTL_MINUTES} minutes. "
        "The token works once. Replace the Redis host if the new machine reaches Redis by another address. "
        "The command starts the node agent, which runs the machine's workers; add -d to run it in the background, then add the machine under Compute > Nodes to choose its workers."
    )
    if has_credentials:
        text += " The Redis password is hidden (***): fill it in from the server's REDIS_URL."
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
    redis_url = settings.REDIS_URL if reveal_credentials else mask_url_credentials(settings.REDIS_URL)
    return {
        "registration_id": registration_id,
        "command": f"REDIS_URL={redis_url} {JOIN_TOKEN_ENV}={token} {WORKER_COMMAND}",
        "token_expires_at": expires_at,
        "install_command": install_command(),
        "instructions": _instructions(redis_url != settings.REDIS_URL, bool(settings.COMPUTE_WORKER_PACKAGE.strip())),
    }
