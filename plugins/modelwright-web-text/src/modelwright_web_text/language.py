"""Detect language: fastText's language identification model (176 languages) labels each text, and the step keeps
the languages asked for. The same model checks generated text: the ``language`` verifier drops generated rows not in
the languages asked for.

The model (``lid.176.ftz``, under 1 MB, CC BY-SA 3.0) is downloaded on first use into
``<RUNTIME_PATH>/models/fasttext/``; a step can name a copy of its own instead (an air-gapped server).
"""

from __future__ import annotations

import logging
import threading
import urllib.request
from pathlib import Path
from typing import Any

import fasttext
from pydantic import Field

from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.verifiers import Verifier, VerifierSettings, VerifyResult
from backend.core.features.data_pipelines.rows import Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, split_names
from backend.core.platform.config import settings

logger = logging.getLogger(__name__)

MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
MODEL_NAME = "lid.176.ftz"
DOWNLOAD_TIMEOUT_SECONDS = 60
LABEL_PREFIX = "__label__"

_models: dict[Path, Any] = {}
_lock = threading.Lock()


class LanguageSettings(StepSettings):
    column: str = Field(default="text", json_schema_extra={"label": "Text column", "type": "text", "columns": "one"})
    keep: str = Field(
        default="en",
        description="Language codes to keep, comma-separated (en, de, el, ...); empty = keep all and only label them",
        json_schema_extra={"label": "Keep languages", "type": "text"},
    )
    min_score: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Texts the model is less sure of are dropped",
        json_schema_extra={"label": "Least confidence", "type": "number", "step": 0.05},
    )
    model_path: str = Field(
        default="",
        description=f"A copy of {MODEL_NAME} under the runtime folder or INPUT_PATH_ROOTS; empty = download it once",
        json_schema_extra={"label": "Model file", "type": "text"},
    )


def default_model_path() -> Path:
    return Path(settings.RUNTIME_PATH) / "models" / "fasttext" / MODEL_NAME


def _download(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    logger.info("Downloading the fastText language model to %s", target)
    with urllib.request.urlopen(MODEL_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, partial.open("wb") as out:
        out.write(response.read())
    partial.replace(target)


def load_model(path: Path) -> Any:
    """The model at ``path`` (downloaded first when it is the default and missing), loaded once per process."""
    with _lock:
        if path not in _models:
            if not path.exists() and path == default_model_path():
                _download(path)
            _models[path] = fasttext.load_model(str(path))
        return _models[path]


def _model(node_id: str, s: LanguageSettings, ctx: RunContext) -> Any:
    path = ctx.check_path(s.model_path) if s.model_path else default_model_path()
    try:
        return load_model(path)
    except (OSError, ValueError) as exc:
        raise StepError(f"Cannot load the language model {path.name}: {exc}", node_id, "model_path") from exc


def run_language(node_id: str, s: LanguageSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    if not s.column.strip():
        raise StepError("Enter the text column", node_id, "column")
    if rows and not any(s.column in row.fields for row in rows):
        raise StepError(f"No column {s.column!r} in the input", node_id, "column")
    wanted = {code.lower() for code in split_names(s.keep)}
    model = _model(node_id, s, ctx)
    out = []
    for row in rows:
        ctx.checkpoint()
        if s.column not in row.fields:
            out.append(row)
            continue
        text = " ".join(str(row.fields.get(s.column) or "").split())  # fastText reads one line
        labels: tuple[str, ...] = ()
        scores: tuple[float, ...] = ()
        if text:
            labels, scores = model.predict(text, k=1)
        language = labels[0].removeprefix(LABEL_PREFIX) if labels else None
        score = round(float(scores[0]), 4) if len(scores) else 0.0
        if score < s.min_score or (wanted and language not in wanted):
            continue
        out.append(row.with_fields(language=language, language_score=score))
    return StepResult(out, outputs=f"{len(rows) - len(out):,} texts dropped")


STEP = StepDef(
    id="detect_language",
    name="Detect language",
    category="transform",
    description="Labels each text with its language (fastText, 176 languages) and keeps the languages you list.",
    settings=LanguageSettings,
    run=run_language,
    summary=lambda s: f"{s.keep or 'all'} · ≥ {s.min_score:g}",
    modalities=("text",),
)


class LanguageVerifierSettings(VerifierSettings):
    columns: list[str] = Field(
        default_factory=lambda: ["text", "response"],
        min_length=1,
        description="Columns to check (those a row lacks are skipped)",
        json_schema_extra={"label": "Text columns", "type": "tags"},
    )
    keep: list[str] = Field(
        default_factory=lambda: ["en"],
        min_length=1,
        description="Language codes a text may be in (en, de, el, ...)",
        json_schema_extra={"label": "Languages", "type": "tags"},
    )
    min_score: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Texts the model is less sure of are dropped",
        json_schema_extra={"label": "Least confidence", "type": "probability"},
    )


def check_language(records: list[GeneratedRecord], s: LanguageVerifierSettings, ctx: GenerationContext) -> VerifyResult:
    wanted = {code.strip().lower() for code in s.keep if code.strip()}
    if not wanted:
        raise GeneratorError("Enter at least one language code", "keep")
    try:
        model = load_model(default_model_path())
    except (OSError, ValueError) as exc:
        raise GeneratorError(f"Cannot load the language model {MODEL_NAME}: {exc}") from exc
    kept = []
    found: dict[str, int] = {}
    for index, record in enumerate(records):
        if index % 500 == 0:
            ctx.checkpoint()
        texts = [" ".join(v.split()) for c in s.columns if isinstance(v := record.fields.get(c), str)]
        ok = True
        for text in filter(None, texts):
            labels, scores = model.predict(text, k=1)
            language = labels[0].removeprefix(LABEL_PREFIX) if labels else ""
            found[language] = found.get(language, 0) + 1
            if language not in wanted or (float(scores[0]) if len(scores) else 0.0) < s.min_score:
                ok = False
                break
        if ok:
            kept.append(record)
    dropped = len(records) - len(kept)
    return VerifyResult(
        kept, {"wrong_language": dropped} if dropped else {}, {"languages": dict(sorted(found.items()))}
    )


VERIFIER = Verifier(
    id="language",
    name="Language",
    description="Drops texts not in the languages you list (fastText language identification, 176 languages).",
    modalities=frozenset({"text"}),
    settings=LanguageVerifierSettings,
    check=check_language,
)
