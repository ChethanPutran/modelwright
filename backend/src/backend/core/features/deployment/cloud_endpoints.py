"""Cloud deployments as the Deployments screen uses them: live status, 'Try it' and delete of a managed endpoint.

A cloud deployment step keeps its target and settings (region, project, endpoint name, ``secret://NAME`` of the
credentials); the endpoint is found again from them. Credentials are read from the project's secret store for each
call (the read is recorded in the secret's use log, as for a running step) and are never returned or logged.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import SecretStr

from backend.core.engines.ml.serving.cloud.base import CloudCredentialsError, CloudTarget, EndpointState
from backend.core.engines.ml.serving.cloud.registry import get_target
from backend.core.engines.ml.serving.config import DeploymentConfig
from backend.core.engines.ml.serving.logs import LogLine
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX

logger = logging.getLogger(__name__)

SECRET_STAGE = "deployment"  # the stage a secret must be allowed for (secrets/runtime.py STAGE_OF_NODE_TYPE)
SecretReader = Callable[[str, str, str], Awaitable[str]]  # (project id, secret name, reader) -> value
LogReader = Callable[[str | None, int], Awaitable[list["LogLine"]]]  # (since, limit) -> lines, oldest first


async def read_secret(project_id: str, name: str, reader: str) -> str:
    from backend.core.tenancy.secrets.store import get_secret_store

    return await get_secret_store().resolve(project_id, name, SECRET_STAGE, None, reader)


class CloudEndpoints:
    """Status, invoke and delete of the endpoint behind a cloud deployment step."""

    def __init__(self, secrets: SecretReader = read_secret, targets: Callable[[str], CloudTarget] = get_target) -> None:
        self._secrets = secrets
        self._targets = targets

    @staticmethod
    def config(step: dict[str, Any]) -> DeploymentConfig:
        return DeploymentConfig.model_validate(step.get("settings") or {})

    async def _resolve(
        self, project_id: str, step: dict[str, Any]
    ) -> tuple[CloudTarget, DeploymentConfig, str, SecretStr | None]:
        config = self.config(step)
        target = self._targets(config.deployment_target)
        target.require_available()
        reference = config.cloud_credentials
        credentials = None
        if reference:
            try:
                value = await self._secrets(
                    project_id, reference.removeprefix(REFERENCE_PREFIX), f"Deployments screen · {step['job_id']}"
                )
            except PermissionError as exc:  # SecretAccessError: missing, or not allowed for the deployment stage
                raise CloudCredentialsError(str(exc)) from exc
            credentials = SecretStr(value)
        return target, config, target.endpoint_name(config, str(step["job_id"])), credentials

    async def status(self, project_id: str, step: dict[str, Any]) -> EndpointState:
        target, config, name, credentials = await self._resolve(project_id, step)
        return await asyncio.to_thread(target.status, name, config, credentials)

    async def invoke(
        self, project_id: str, step: dict[str, Any], route: str | None, body: dict[str, Any]
    ) -> dict[str, Any]:
        target, config, name, credentials = await self._resolve(project_id, step)
        answer = await asyncio.to_thread(target.invoke, name, config, credentials, route or "/predict", body)
        return answer.model_dump()

    async def log_reader(self, project_id: str, step: dict[str, Any]) -> LogReader | None:
        """``read(since, limit)`` of the endpoint's server output, or None when its target has no log reader. The
        credentials are read once here, not on every poll, so the secret's use log gets one entry per stream."""
        if not self._targets(self.config(step).deployment_target).supports_logs:
            return None
        target, config, name, credentials = await self._resolve(project_id, step)

        async def read(since: str | None, limit: int) -> list[LogLine]:
            return await asyncio.to_thread(target.logs, name, config, credentials, since, limit)

        return read

    async def delete(self, project_id: str, step: dict[str, Any]) -> dict[str, Any]:
        target, config, name, credentials = await self._resolve(project_id, step)
        await asyncio.to_thread(target.delete, name, config, credentials)
        logger.info("Deleted %s endpoint %s of deployment %s", target.id, name, step["job_id"])
        return {"deployment_id": str(step["job_id"]), "target": target.id, "endpoint_name": name, "deleted": True}
