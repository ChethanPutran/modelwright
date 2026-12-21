"""Train a tokenizer on the dataset; saved so AutoTokenizer can load it."""

import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import TokenizationJob
from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class TokenizationHandler(BaseHandler[TokenizationJob]):
    async def execute(self, job: TokenizationJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.dataset_path:
                raise ValueError("No corpus: connect a data step or set dataset_path")
            out_dir = Path(c.output_path) if c.output_path else project_output_path(settings.MODEL_STORAGE_PATH, "tokenizers", job_project(job), str(job.job_id))
            result: dict[str, Any] = await self._run_with_progress(
                job, lambda report: train_tokenizer(
                    c.dataset_path, out_dir.resolve(), tokenizer_type=c.tokenizer_type, vocab_size=c.vocab_size,
                    min_frequency=c.min_frequency, text_field=c.text_field or None, lowercase=c.lowercase,
                    report=lambda p, m: report(p, m)))
            st = result["stats"]
            result.update({"success": True, "dataset_path": c.dataset_path,
                           "summary": f"{st['tokenizer_type']} tokenizer, vocab {st['vocab_size']}, "
                                      f"{st['chars_per_token']} chars/token"})
            c.tokenizer_path = result["output_path"]
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Tokenization failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
