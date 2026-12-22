"""Data generation (D25): generator kinds per modality, verifiers, the generator document and the run.

Pure code: no store, no HTTP, no pipeline engine. The saved generators, previews and runs are
``core/features/data_generators``; data pipelines use a generator through their ``generator`` source step.
"""

from backend.core.engines.data_generation.config import (
    DEFAULT_PREVIEW_ROWS,
    DEFAULT_RUN_ROWS,
    MAX_PREVIEW_ROWS,
    MAX_ROWS_PER_RUN,
)
from backend.core.engines.data_generation.document import (
    GeneratorDocument,
    ParsedGenerator,
    default_document,
    parse,
)
from backend.core.engines.data_generation.kinds import GENERATOR_KINDS, GeneratorKind
from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.run import GenerationResult, generate
from backend.core.engines.data_generation.verifiers import VERIFIERS, Verifier

__all__ = [
    "DEFAULT_PREVIEW_ROWS",
    "DEFAULT_RUN_ROWS",
    "GENERATOR_KINDS",
    "MAX_PREVIEW_ROWS",
    "MAX_ROWS_PER_RUN",
    "VERIFIERS",
    "GeneratedRecord",
    "GenerationContext",
    "GenerationResult",
    "GeneratorDocument",
    "GeneratorError",
    "GeneratorKind",
    "ParsedGenerator",
    "Verifier",
    "default_document",
    "generate",
    "parse",
]
