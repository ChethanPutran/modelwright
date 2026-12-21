"""Clean, filter, dedupe, chunk and split collected documents into a dataset."""

import logging
from pathlib import Path
from typing import Any

from backend.common.job_models import PreprocessingJob
from backend.core.engines.ml.modalities.text.preprocess import PreprocessOptions, preprocess
from backend.core.engines.ml.modalities.text.preprocess_spark import SparkOptions, preprocess_spark
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler
from backend.core.platform.config import settings
from backend.core.tenancy.projects import job_project, project_output_path

logger = logging.getLogger(__name__)


class PreprocessingHandler(BaseHandler[PreprocessingJob]):
    async def execute(self, job: PreprocessingJob) -> dict[str, Any]:
        await self._mark_started(job)
        c = job.config
        try:
            if not c.input_path:
                raise ValueError("No input data: connect a data collection step or set input_path")
            out_dir = Path(c.output_path) if c.output_path else project_output_path(settings.DATA_STORAGE_PATH, "processed", job_project(job), str(job.job_id))
            opts = PreprocessOptions(
                clean_method=c.clean_method, lowercase=c.lowercase, remove_urls=c.remove_urls,
                remove_stopwords=c.remove_stopwords, normalize_text=c.normalize_text,
                min_doc_length=c.min_doc_length, max_doc_length=c.max_doc_length, language=c.language,
                dedup_threshold=c.dedup_threshold, extract_keywords=c.extract_keywords,
                extract_entities=c.extract_entities, chunk_size_words=c.chunk_size_words,
                chunk_overlap_words=c.chunk_overlap_words, validation_split=c.validation_split, test_split=c.test_split,
                text_field=c.text_field or None,
            )
            if c.engine == "pyspark":
                spark = SparkOptions(
                    master=settings.SPARK_MASTER_URL, cores=c.spark_cores, memory_gb=c.spark_memory_gb,
                    conf={k.strip(): v.strip() for k, _, v in (e.partition("=") for e in settings.SPARK_CONF)},
                )
                result: dict[str, Any] = await self._run_with_progress(
                    job, lambda report: preprocess_spark(c.input_path, out_dir.resolve(), opts, spark,
                                                         report=lambda p, m: report(p, m)))
            else:
                result = await self._run_with_progress(
                    job, lambda report: preprocess(c.input_path, out_dir.resolve(), opts,
                                                   report=lambda p, m: report(p, m)))
            s = result["stats"]
            result.update({"success": True, "input_path": c.input_path,
                           "summary": f"{s['kept_documents']}/{s['input_documents']} documents kept → "
                                      f"{s['train_chunks']} train / {s['validation_chunks']} validation"
                                      + (f" / {s['test_chunks']} test" if s.get('test_chunks') else "") + " chunks"})
            c.metrics = s
            job.result = result
            await self._mark_completed(job, result)
            return result
        except Exception as e:
            logger.error("Preprocessing failed: %s", e)
            await self._mark_failed(job, str(e))
            raise
