"""Data pipelines (d11 §5, d21 "DataPipeline"): graphs of data steps that turn a source into a new dataset version.

- ``steps/``: the step catalog (sources, image and table transforms, split, output), each with a settings model.
- ``graph``: document checks, run order, input merging, YAML. ``engine``: runs the steps up to one node.
- ``preview`` / ``profile``: a sampled run as before/after samples, schema, stats and diagnostics; ``preview_worker``
  runs it in a child process with a hard time limit.
- ``build`` / ``writer``: a full run written into the dataset store with its provenance (a pipeline job).
- ``codegen``: the Code view, the pipeline as a script for its framework (``write_script``).
- ``store``: cached previews (``data_previews``). ``service``: the operations behind ``/data-pipelines``.
"""

from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.features.data_pipelines.build import build_dataset
from backend.core.features.data_pipelines.codegen.script import write_script
from backend.core.features.data_pipelines.config import DEFAULT_SAMPLE_ROWS, MAX_SAMPLE_ROWS
from backend.core.features.data_pipelines.frameworks import framework_options
from backend.core.features.data_pipelines.graph import DocumentError
from backend.core.features.data_pipelines.rows import PreviewTimeout, RunStopped, StepError
from backend.core.features.data_pipelines.service import DataPipelineService, PreviewNotFoundError
from backend.core.features.data_pipelines.steps import step_catalog
from backend.core.features.data_pipelines.store import PreviewStore, get_preview_store, reset_preview_store

__all__ = [
    "DEFAULT_SAMPLE_ROWS",
    "MAX_SAMPLE_ROWS",
    "DataPipelineBuildConfig",
    "DataPipelineService",
    "DocumentError",
    "PreviewNotFoundError",
    "PreviewStore",
    "PreviewTimeout",
    "RunStopped",
    "StepError",
    "build_dataset",
    "framework_options",
    "get_preview_store",
    "reset_preview_store",
    "step_catalog",
    "write_script",
]
