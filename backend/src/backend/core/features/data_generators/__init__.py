"""Data generators (D25): the Generators screen's saved generators, their previews, runs and reports.

- ``service``: documents (``WorkspaceStore`` kind ``generator``), previews and run configs on the data-pipeline
  machinery (a ``generator`` step and a ``write_dataset`` step), runs and reports from the run history.
- ``catalog``: the kinds and verifiers with their form fields, for ``GET /data-generators/kinds`` and ``/verifiers``.
The generator kinds and verifiers themselves are ``core/engines/data_generation``.
"""

from backend.core.features.data_generators.catalog import kind_catalog, verifier_catalog
from backend.core.features.data_generators.service import (
    DataGeneratorService,
    GeneratorNotFoundError,
    run_document,
)

__all__ = ["DataGeneratorService", "GeneratorNotFoundError", "kind_catalog", "run_document", "verifier_catalog"]
