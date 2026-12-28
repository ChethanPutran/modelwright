"""The generator source step (D25): rows from a saved data generator of the project, or the newest dataset it wrote.

The step names the generator and a revision (0 = the latest); it does not copy the generator's settings. The service
looks the generator up before the graph runs and puts its document in ``RunContext.generators`` under
``generator_key(id, revision)``, so the step itself reads no store. Generated rows have ``variant = "synthetic"``, so
the split step can keep them in train; the step's ``metrics`` (generator, revision, seed and what the verifiers dropped)
are kept in the node stats of previews and of the written dataset.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

from pydantic import Field

from backend.core.engines.data_generation import (
    DEFAULT_PREVIEW_ROWS,
    DEFAULT_RUN_ROWS,
    MAX_ROWS_PER_RUN,
    GenerationContext,
    GeneratorError,
    ParsedGenerator,
    generate,
    parse,
)
from backend.core.engines.data_generation.kinds.fitted_table import columns_of as fitted_columns
from backend.core.features.data_pipelines.rows import ImageRef, Row, RunContext, StepError
from backend.core.features.data_pipelines.steps.base import StepDef, StepResult, StepSettings, opt
from backend.core.features.data_pipelines.steps.sources import (
    TABLE_FILE_SUFFIXES,
    SourceSettings,
    run_image_folder,
    run_table_file,
)

STEP_ID = "generator"
MOSTLY_DROPPED = 0.5  # warn when the verifiers drop more than this share


def generator_key(generator_id: str, revision: int) -> str:
    """The key of a looked-up generator in ``RunContext.generators``; revision 0 is the latest."""
    return f"{generator_id}@{revision}"


class GeneratorStepSettings(StepSettings):
    generator_id: str = Field(
        default="",
        description="A data generator of this project",
        json_schema_extra={"label": "Generator", "type": "select"},
    )
    revision: int = Field(
        default=0,
        ge=0,
        description="The generator's revision to use; 0 follows the latest",
        json_schema_extra={"label": "Revision", "type": "number"},
    )
    mode: Literal["generate", "latest_dataset"] = Field(
        default="generate",
        json_schema_extra={
            "label": "Rows from",
            "type": "select",
            "options": [opt("generate", "Generate new rows"), opt("latest_dataset", "The newest dataset it wrote")],
        },
    )
    rows: int = Field(
        default=DEFAULT_RUN_ROWS,
        ge=1,
        le=MAX_ROWS_PER_RUN,
        description="Rows to generate in a build (a preview makes fewer)",
        json_schema_extra={"label": "Rows", "type": "number"},
    )
    max_cost: float = Field(
        default=0.0,
        ge=0.0,
        le=100_000.0,
        description="For generators that call a paid model: this step's cost cap ($); 0 keeps the generator's own",
        json_schema_extra={"label": "Cost cap ($)", "type": "number", "step": 0.5, "showWhen": {"mode": ["generate"]}},
    )


def _entry(node_id: str, s: GeneratorStepSettings, ctx: RunContext) -> dict[str, Any]:
    if not s.generator_id:
        raise StepError("Choose a generator", node_id, "generator_id")
    entry = ctx.generators.get(generator_key(s.generator_id, s.revision))
    if entry is None:
        what = f"revision {s.revision} of generator" if s.revision else "generator"
        raise StepError(f"No {what} {s.generator_id!r} in this project", node_id, "generator_id")
    return entry


def _latest_dataset(node_id: str, entry: dict[str, Any], ctx: RunContext) -> StepResult:
    dataset_id = entry.get("latest_dataset_id")
    if not dataset_id:
        raise StepError(
            f"{entry['name']} has not written a dataset yet; generate it first or generate rows here", node_id, "mode"
        )
    path = ctx.dataset_path(dataset_id)
    tables = (
        [f for f in sorted(path.glob("data.*")) if f.suffix.lower() in TABLE_FILE_SUFFIXES] if path.is_dir() else []
    )
    if tables:
        return run_table_file(node_id, SourceSettings(path=str(tables[0])), [], ctx)
    if path.is_file():
        return run_table_file(node_id, SourceSettings(dataset_id=dataset_id), [], ctx)
    return run_image_folder(node_id, SourceSettings(dataset_id=dataset_id), [], ctx)


def _references(
    node_id: str, parsed: ParsedGenerator, ctx: RunContext, whole: bool = True
) -> tuple[dict[tuple[str, str], list[str]], dict[str, list[dict[str, Any]]]]:
    """What the generator and its verifier chain compare with or learn from, every row (the sampled rows when ``whole``
    is false): texts by (dataset id, column) for decontamination and rows by dataset id for fidelity and for kinds
    that learn from a table (``reference``)."""
    texts: dict[tuple[str, str], list[str]] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    source = dataclasses.replace(ctx, sample_rows=None) if whole else ctx
    loaded: dict[str, StepResult] = {}

    def rows_of(dataset_id: str) -> StepResult:
        if dataset_id not in loaded:
            entry = {"name": "the reference dataset", "latest_dataset_id": dataset_id}
            loaded[dataset_id] = _latest_dataset(node_id, entry, source)
        return loaded[dataset_id]

    wants = [(parsed.kind.reference, parsed.settings, parsed.kind.reference_field)] + [
        (v.reference, s, "dataset_id") for v, s in parsed.verifiers
    ]
    for reference, settings, field_name in wants:
        dataset_id = getattr(settings, field_name, "")
        if not dataset_id or reference is None:
            continue
        if reference == "rows":
            if dataset_id not in tables:
                tables[dataset_id] = [dict(row.fields) for row in rows_of(dataset_id).rows]
            continue
        column = getattr(settings, "reference_column", "")
        if not column or (dataset_id, column) in texts:
            continue
        found = [v for row in rows_of(dataset_id).rows if isinstance(v := row.fields.get(column), str)]
        if not found:
            raise StepError(f"The evaluation dataset has no text column {column!r}", node_id, "generator_id")
        texts[(dataset_id, column)] = found
    return texts, tables


def _columns_row(node_id: str, parsed: ParsedGenerator, ctx: RunContext) -> StepResult:
    """One empty row with the kind's columns: what a column lookup needs, without paying for a model call or fitting
    one. A kind that learns from a table takes the columns from (a sample of) that table."""
    if parsed.kind.fits_model:
        _, tables = _references(node_id, parsed, ctx, whole=False)
        columns = fitted_columns(parsed.settings, tables.get(parsed.settings.dataset_id, []))
    else:
        columns = parsed.settings.columns() if hasattr(parsed.settings, "columns") else []
    mark = parsed.document.output.mark_column
    fields: dict[str, Any] = {column: "" for column in columns} | ({mark: 1} if mark else {})
    return StepResult([Row(id="g0", fields=fields, variant="synthetic")], outputs="columns only")


def run_generator(node_id: str, s: GeneratorStepSettings, rows: list[Row], ctx: RunContext) -> StepResult:
    entry = _entry(node_id, s, ctx)
    if s.mode == "latest_dataset":
        return _latest_dataset(node_id, entry, ctx)
    try:
        parsed = parse(entry["document"])
    except GeneratorError as exc:
        raise StepError(f"{entry['name']}: {exc}", node_id, "generator_id") from exc
    slow = parsed.kind.calls_model or parsed.kind.fits_model
    if ctx.columns_only and slow:
        return _columns_row(node_id, parsed, ctx)
    count = min(s.rows, ctx.sample_rows) if ctx.sample_rows is not None else s.rows
    if ctx.sample_rows is not None and slow:
        count = min(count, DEFAULT_PREVIEW_ROWS)  # a preview of a paid or heavy model stays small
    work_dir = ctx.work_dir / node_id if ctx.work_dir is not None else None

    def secret(name: str) -> str:
        if name in ctx.secrets:
            return ctx.secrets[name]
        reason = ctx.secret_errors.get(name, "it was not read for this run")
        raise GeneratorError(f"secret://{name} cannot be used: {reason}", "settings.api_key")

    gen_ctx = GenerationContext(
        seed=parsed.document.seed,
        preview=ctx.sample_rows is not None,
        checkpoint=ctx.checkpoint,
        work_dir=work_dir,
        secret=secret,
        cache_dir=ctx.cache_dir,
        max_cost=s.max_cost or None,
        progress=lambda fraction, message: ctx.progress(node_id, fraction, message),
        llm_client=ctx.llm_client,
    )
    gen_ctx.references, gen_ctx.reference_rows = _references(node_id, parsed, ctx)
    try:
        result = generate(parsed, count, gen_ctx)
    except GeneratorError as exc:
        field = "rows" if exc.field == "rows" else "generator_id"
        raise StepError(f"{entry['name']}: {exc}", node_id, field) from exc
    mark = parsed.document.output.mark_column
    out = []
    for index, record in enumerate(result.records):
        fields = {**record.fields, mark: 1} if mark else dict(record.fields)
        image = ImageRef(str(record.image), str(work_dir)) if record.image is not None and work_dir else None
        audio = str(record.audio) if record.audio is not None and work_dir else None
        out.append(Row(id=f"g{index}", fields=fields, image=image, variant="synthetic", audio=audio))
    funnel = result.funnel()
    warnings: list[tuple[str, str | None]] = []
    if not out:
        raise StepError(f"{entry['name']}: the verifiers dropped every generated row ({funnel['dropped']})", node_id)
    if funnel["generated"] and 1 - len(out) / funnel["generated"] > MOSTLY_DROPPED:
        reasons = ", ".join(f"{reason} {n:,}" for reason, n in funnel["dropped"].items())
        warnings.append((f"The verifiers dropped most generated rows ({reasons})", None))
    metrics = {
        "generator_id": s.generator_id,
        "generator_name": entry["name"],
        "revision": entry["revision"],
        "kind": parsed.kind.id,
        "seed": parsed.document.seed,
        "funnel": funnel,
        "verifiers": result.metrics,
        **({"generation": result.generation} if result.generation else {}),
    }
    return StepResult(out, warnings=warnings, outputs=f"{len(out):,} of {funnel['generated']:,} kept", metrics=metrics)


def _summary(s: GeneratorStepSettings) -> str:
    if not s.generator_id:
        return "not set"
    revision = f"r{s.revision}" if s.revision else "latest"
    return f"{s.generator_id} · {revision}" + (f" · {s.rows:,} rows" if s.mode == "generate" else " · newest dataset")


def referenced_generators(document: dict[str, Any]) -> list[tuple[str, int]]:
    """(generator id, revision) of every generator step of a data-pipeline document."""
    found = []
    for node in document.get("nodes") or []:
        if isinstance(node, dict) and node.get("step") == STEP_ID:
            settings = node.get("settings") or {}
            generator_id = str(settings.get("generator_id") or "")
            if generator_id:
                try:
                    revision = max(0, int(settings.get("revision") or 0))
                except (TypeError, ValueError):
                    revision = 0
                found.append((generator_id, revision))
    return found


STEPS = [
    StepDef(
        id=STEP_ID,
        name="Generator",
        category="source",
        icon="generators",
        description="Rows from one of the project's data generators: newly generated and verified, or its newest dataset.",
        settings=GeneratorStepSettings,
        run=run_generator,
        summary=_summary,
    ),
]

__all__ = ["STEPS", "GeneratorStepSettings", "generator_key", "referenced_generators", "run_generator"]
