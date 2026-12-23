"""Engines the Preprocessing and Featurize stages can run on besides the built-in one (D23 §10.1), as a registry.

The built-in engine (``pandas``: one process) is always there and is not listed here. Other engines come from plugins
(kind ``processing_engine``, e.g. ``modelwright-spark`` adds ``pyspark``), which register a ``ProcessingEngine``:
the stages it runs, its own form fields (shown when it is chosen), and the compute environment its steps need.
Without the plugin the engine is unknown: the stage catalog does not offer it and a step naming it fails with what
to install.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ENGINE = "pandas"
DEFAULT_LABEL = "Single process (default)"

Report = Callable[[float, str], None] | None
# (input_path, output_dir, preprocess options, the stage's config, report) -> the stage result
PreprocessText = Callable[[str, Path, Any, Any, Report], dict[str, Any]]
# (dataset_path, output_dir, the stage's config, report=...) -> the stage result; ``report`` is passed by keyword, as
# to the modalities' featurizers
Featurize = Callable[..., dict[str, Any]]


class EngineUnavailableError(ValueError):
    """A step names an engine that is not registered here, or that does not run its stage or data type."""


@dataclass(frozen=True)
class ProcessingEngine:
    """An engine: ``preprocess_text`` runs the Preprocessing stage, ``featurize`` the Featurize stage for the data
    types it lists. ``fields`` are stage-catalog fields of its own settings, shown when the engine is chosen.
    ``environment`` is the compute environment its steps run in (None: the base worker)."""

    id: str
    label: str
    preprocess_text: PreprocessText | None = None
    featurize: Mapping[str, Featurize] = field(default_factory=dict)
    fields: tuple[dict[str, Any], ...] = ()
    environment: str | None = None


ENGINES: dict[str, ProcessingEngine] = {}


def register_engine(engine: ProcessingEngine) -> Callable[[], None]:
    """Add an engine (a plugin's); returns the undo. A taken id, or the built-in one, is refused."""
    if engine.id == DEFAULT_ENGINE or engine.id in ENGINES:
        raise ValueError(f"processing engine {engine.id!r} is already registered")
    ENGINES[engine.id] = engine

    def undo() -> None:
        ENGINES.pop(engine.id, None)

    return undo


def _get(engine_id: str) -> ProcessingEngine:
    engine = ENGINES.get(engine_id)
    if engine is None:
        raise EngineUnavailableError(
            f"The {engine_id!r} engine is not installed here: it comes with a plugin (pyspark: modelwright-spark); "
            f"install it or use the {DEFAULT_LABEL.lower()} engine"
        )
    return engine


def text_preprocessor(engine_id: str) -> PreprocessText:
    """The Preprocessing stage's function of ``engine_id`` (not the built-in one)."""
    engine = _get(engine_id)
    if engine.preprocess_text is None:
        raise EngineUnavailableError(f"The {engine.label} engine does not run the Preprocessing stage")
    return engine.preprocess_text


def featurizer(engine_id: str, modality: str) -> Featurize:
    """The Featurize stage's function of ``engine_id`` for ``modality`` (not the built-in one)."""
    engine = _get(engine_id)
    run = engine.featurize.get(modality)
    if run is None:
        types = ", ".join(engine.featurize) or "no"
        raise EngineUnavailableError(
            f"The {engine.label} engine featurizes {types} data; '{modality}' runs on the {DEFAULT_LABEL.lower()} engine"
        )
    return run


def preprocessing_engines() -> list[ProcessingEngine]:
    return [engine for engine in ENGINES.values() if engine.preprocess_text is not None]


def featurize_engines() -> list[ProcessingEngine]:
    return [engine for engine in ENGINES.values() if engine.featurize]
