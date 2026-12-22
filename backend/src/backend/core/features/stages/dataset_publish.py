"""Publish a dataset: upload the upstream dataset (a folder or a file) to a Hugging Face Hub dataset repository."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import DatasetPublishJob
from backend.core.engines.ml.hub import push_folder
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.tenancy.secrets.runtime import REFERENCE_PREFIX, step_secret

logger = logging.getLogger(__name__)


class DatasetPublishHandler(BaseHandler[DatasetPublishJob]):
    """The repository is created private unless the step says otherwise. The token is a ``secret://NAME`` reference
    read for this step only."""

    async def execute(self, job: DatasetPublishJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.dataset_path:
                raise ValueError("Publishing needs a dataset: connect a data step before it or set a path")
            if not c.hub_repo:
                raise ValueError("Publishing needs the Hub repository (owner/name) to upload to")
            if not c.hub_token:
                raise ValueError("Publishing needs 'Hub token': a secret holding a token with write access")
            token = step_secret(c.hub_token.removeprefix(REFERENCE_PREFIX))
            await self._report(job, 20, f"Uploading to the Hub: {c.hub_repo}")
            note = c.description or "Uploaded from Modelwright"
            url = await asyncio.to_thread(
                push_folder, c.hub_repo, Path(c.dataset_path), token, "dataset", c.hub_private, note
            )
            result = {
                "success": True,
                "hub_url": url,
                "hub_repo": c.hub_repo,
                "private": c.hub_private,
                "summary": f"Uploaded to {url}",
            }
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Dataset publish failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
