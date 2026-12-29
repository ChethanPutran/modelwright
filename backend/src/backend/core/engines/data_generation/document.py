"""A saved generator's document: which kind, its settings, the seed, the verifier chain and what a run writes.

``parse`` checks a document against the kind and verifier registries and returns the settings as their models; every
error is a GeneratorError naming the field (``settings.n_classes``, ``verifiers.1.max_class_share``), so the screen can
mark it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.core.engines.data_generation.config import DEFAULT_RUN_ROWS, MAX_EXCLUSIONS, MAX_ROWS_PER_RUN, MAX_SEED
from backend.core.engines.data_generation.kinds import GENERATOR_KINDS, GeneratorKind
from backend.core.engines.data_generation.records import GeneratorError
from backend.core.engines.data_generation.verifiers import VERIFIERS, Verifier
from backend.core.platform.first_party import install_hint, provider

Format = Literal["image_folder", "audio_folder", "audio_text", "csv", "jsonl", "parquet"]
AUDIO_FORMATS = ("audio_folder", "audio_text")


class VerifierStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    settings: dict[str, Any] = Field(default_factory=dict)


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(default="", max_length=120, description="empty: the generator's name")
    format: Format = "csv"
    default_rows: int = Field(default=DEFAULT_RUN_ROWS, ge=1, le=MAX_ROWS_PER_RUN)
    mark_column: str = Field(default="", max_length=64, description="a 0/1 column marking synthetic rows; empty: none")


class GeneratorDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modality: str
    kind: str
    settings: dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    verifiers: list[VerifierStep] = Field(default_factory=list, max_length=20)
    output: OutputSpec = Field(default_factory=OutputSpec)
    exclusions: list[str] = Field(
        default_factory=list,
        max_length=MAX_EXCLUSIONS,
        description="keys of rows marked bad in spot checks (keys.row_key); runs drop rows with these keys",
    )


@dataclass(frozen=True)
class ParsedGenerator:
    document: GeneratorDocument
    kind: GeneratorKind
    settings: Any
    verifiers: list[tuple[Verifier, Any]]


def _first_error(exc: ValidationError, prefix: str) -> GeneratorError:
    first = exc.errors()[0]
    loc = ".".join(str(part) for part in first.get("loc") or ())
    field = f"{prefix}.{loc}" if loc else prefix
    message = str(first.get("msg", "invalid")).removeprefix("Value error, ")
    return GeneratorError(f"{field}: {message}", field)


def parse(document: dict[str, Any]) -> ParsedGenerator:
    """The document as models; GeneratorError (with the field) when a kind, verifier or setting is wrong."""
    try:
        doc = GeneratorDocument.model_validate(document)
    except ValidationError as exc:
        raise _first_error(exc, "document") from exc
    kind = GENERATOR_KINDS.get(doc.kind)
    if kind is None:
        plugin = provider("generator", doc.kind)
        if plugin is not None:
            name = plugin.provides["generator"][doc.kind]
            raise GeneratorError(f"The generator kind {name!r} is not available: {install_hint(plugin)}", "kind")
        raise GeneratorError(f"Unknown generator kind {doc.kind!r}", "kind")
    if not kind.available:
        raise GeneratorError(f"{kind.name} is not available yet ({kind.disabled_note})", "kind")
    if kind.modality != doc.modality:
        raise GeneratorError(f"{kind.name} makes {kind.modality} data, not {doc.modality}", "modality")
    if doc.output.format == "image_folder" and kind.output != "image_folder":
        raise GeneratorError("An image folder needs images; choose a table format", "output.format")
    if doc.output.format in AUDIO_FORMATS and kind.output != "audio_folder":
        raise GeneratorError("An audio dataset needs audio clips; choose a table format", "output.format")
    try:
        settings = kind.settings.model_validate(doc.settings)
    except ValidationError as exc:
        raise _first_error(exc, "settings") from exc
    chain: list[tuple[Verifier, Any]] = []
    for index, step in enumerate(doc.verifiers):
        verifier = VERIFIERS.get(step.id)
        if verifier is None:
            raise GeneratorError(
                f"Unknown verifier {step.id!r} (a plugin's verifier needs the plugin enabled)", f"verifiers.{index}"
            )
        if doc.modality not in verifier.modalities:
            raise GeneratorError(f"{verifier.name} does not apply to {doc.modality} data", f"verifiers.{index}")
        try:
            chain.append((verifier, verifier.settings.model_validate(step.settings)))
        except ValidationError as exc:
            raise _first_error(exc, f"verifiers.{index}") from exc
    return ParsedGenerator(doc, kind, settings, chain)


def default_document(kind: GeneratorKind) -> dict[str, Any]:
    """A new generator of ``kind``: default settings, the default verifier chain, a format that fits."""
    settings = kind.settings().model_dump(mode="json") if kind.available else {}
    label = settings.get(kind.label_field) if kind.label_field else None
    chain = []
    for verifier in VERIFIERS.values():
        if kind.modality not in verifier.default_for:
            continue
        values = verifier.settings().model_dump(mode="json")
        if "label_column" in values:
            if not label:
                continue
            values["label_column"] = label
        if "text_column" in values and "text_column" in settings:
            values["text_column"] = settings["text_column"]
        chain.append({"id": verifier.id, "settings": values})
    return GeneratorDocument(
        modality=kind.modality,
        kind=kind.id,
        settings=settings,
        verifiers=[VerifierStep.model_validate(step) for step in chain],
        output=OutputSpec(format=kind.output if kind.output in ("image_folder", "audio_folder") else "csv"),
    ).model_dump(mode="json")
