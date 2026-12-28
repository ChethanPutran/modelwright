"""The verifiers of phase 1: validity (missing, non-finite, text length, images that do not decode), duplicates and
label balance. Each drop is counted under a reason."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any

from PIL import Image, UnidentifiedImageError
from pydantic import Field

from backend.core.engines.data_generation.records import GeneratedRecord, GenerationContext, GeneratorError
from backend.core.engines.data_generation.verifiers.base import Verifier, VerifierSettings, VerifyResult
from backend.core.engines.data_generation.verifiers.fidelity import FIDELITY_VERIFIERS
from backend.core.engines.data_generation.verifiers.text_checks import TEXT_VERIFIERS
from backend.core.engines.data_generation.verifiers.text_fidelity import TEXT_FIDELITY_VERIFIERS

ALL = frozenset({"tabular", "timeseries", "image", "text", "audio"})
LABELLED = frozenset({"tabular", "image", "text", "audio"})
MAX_BALANCE_ROUNDS = 50


def _missing(value: Any) -> bool:
    return value is None or value == "" or (isinstance(value, float) and math.isnan(value))


class ValiditySettings(VerifierSettings):
    drop_missing: bool = Field(
        default=True, json_schema_extra={"label": "Drop rows with missing values", "type": "boolean"}
    )
    drop_non_finite: bool = Field(default=True, json_schema_extra={"label": "Drop infinite numbers", "type": "boolean"})
    text_column: str = Field(default="text", json_schema_extra={"label": "Text column", "type": "text"})
    min_text_length: int = Field(
        default=0, ge=0, le=100_000, json_schema_extra={"label": "Shortest text (characters)", "type": "number"}
    )
    max_text_length: int = Field(
        default=0,
        ge=0,
        le=1_000_000,
        description="0 for no limit",
        json_schema_extra={"label": "Longest text (characters)", "type": "number"},
    )


def check_validity(records: list[GeneratedRecord], s: ValiditySettings, ctx: GenerationContext) -> VerifyResult:
    kept: list[GeneratedRecord] = []
    dropped: Counter[str] = Counter()
    for index, record in enumerate(records):
        if index % 1000 == 0:
            ctx.checkpoint()
        reason = None
        if s.drop_missing and any(_missing(v) for v in record.fields.values()):
            reason = "missing_value"
        elif s.drop_non_finite and any(isinstance(v, float) and math.isinf(v) for v in record.fields.values()):
            reason = "non_finite"
        elif isinstance(text := record.fields.get(s.text_column), str) and (
            len(text) < s.min_text_length or (s.max_text_length and len(text) > s.max_text_length)
        ):
            reason = "text_length"
        elif record.image is not None:
            try:
                with Image.open(record.image) as img:
                    img.verify()
            except (OSError, UnidentifiedImageError):
                reason = "bad_image"
        if reason:
            dropped[reason] += 1
        else:
            kept.append(record)
    return VerifyResult(kept, dict(dropped))


class DedupSettings(VerifierSettings):
    columns: list[str] = Field(
        default_factory=list,
        description="Columns that make a row a duplicate; empty for all (and the image's or clip's bytes)",
        json_schema_extra={"label": "Compare columns", "type": "tags"},
    )


def _key(record: GeneratedRecord, columns: list[str]) -> str:
    values = {k: record.fields.get(k) for k in columns} if columns else record.fields
    digest = hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode())
    if record.image is not None and not columns:
        digest.update(record.image.read_bytes())
    if record.audio is not None and not columns:
        digest.update(record.audio.read_bytes())
    return digest.hexdigest()


def check_dedup(records: list[GeneratedRecord], s: DedupSettings, ctx: GenerationContext) -> VerifyResult:
    seen: set[str] = set()
    kept = []
    for index, record in enumerate(records):
        if index % 1000 == 0:
            ctx.checkpoint()
        key = _key(record, s.columns)
        if key not in seen:
            seen.add(key)
            kept.append(record)
    return VerifyResult(kept, {"duplicate": len(records) - len(kept)} if len(kept) < len(records) else {})


class BalanceSettings(VerifierSettings):
    label_column: str = Field(default="label", json_schema_extra={"label": "Label column", "type": "text"})
    max_class_share: float = Field(
        default=1.0,
        ge=0.01,
        le=1.0,
        description="Rows over this share of the largest class are dropped; 1 only reports",
        json_schema_extra={"label": "Largest class share", "type": "probability"},
    )


def check_balance(records: list[GeneratedRecord], s: BalanceSettings, ctx: GenerationContext) -> VerifyResult:
    labels = [str(r.fields[s.label_column]) for r in records if s.label_column in r.fields]
    if not labels:
        return VerifyResult(list(records), metrics={"note": f"no column {s.label_column!r}"})
    counts = Counter(labels)
    if s.max_class_share < 1.0 and s.max_class_share * len(counts) < 1:
        raise GeneratorError(
            f"{len(counts)} classes cannot each stay under {s.max_class_share:.0%}; raise the share", "max_class_share"
        )
    allowed = dict(counts)
    for _ in range(MAX_BALANCE_ROUNDS):
        total = sum(allowed.values())
        over = {label: n for label, n in allowed.items() if n / total > s.max_class_share + 1e-9}
        if not over:
            break
        for label in over:
            others = total - allowed[label]
            allowed[label] = max(1, math.floor(s.max_class_share * others / (1 - s.max_class_share)))
    ctx.checkpoint()
    taken: Counter[str] = Counter()
    kept = []
    for record in records:
        if s.label_column in record.fields:
            label = str(record.fields[s.label_column])
            if taken[label] >= allowed[label]:
                continue
            taken[label] += 1
        kept.append(record)
    dropped = len(records) - len(kept)
    return VerifyResult(kept, {"class_cap": dropped} if dropped else {}, {"label_counts": dict(sorted(taken.items()))})


VERIFIERS: dict[str, Verifier] = {
    v.id: v
    for v in (
        Verifier(
            id="validity",
            name="Validity",
            description="Drops rows with missing or infinite values, texts outside a length range and images that do not decode.",
            modalities=ALL,
            settings=ValiditySettings,
            check=check_validity,
            default_for=ALL,
        ),
        Verifier(
            id="dedup",
            name="Duplicates",
            description="Drops rows equal to an earlier one (on chosen columns, or all values and the image bytes).",
            modalities=ALL,
            settings=DedupSettings,
            check=check_dedup,
            default_for=ALL,
        ),
        Verifier(
            id="balance",
            name="Label balance",
            description="Counts rows per label and can cap the largest classes.",
            modalities=LABELLED,
            settings=BalanceSettings,
            check=check_balance,
            default_for=LABELLED,
        ),
        *TEXT_VERIFIERS,
        *FIDELITY_VERIFIERS,
        *TEXT_FIDELITY_VERIFIERS,
    )
}
