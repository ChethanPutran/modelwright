"""A build: the whole data graph on every row, written as a new version of the output dataset.

Runs in a pipeline step thread (``handlers/data_pipeline_handler.py``). Progress: planning the steps is the first 30%,
writing rows the rest. A stopped or failed build removes what it wrote, so a dataset version is always complete; the
version records ``produced_by = {execution_id, pipeline_id, pipeline_name, revision}``.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from backend.core.engines.datasets.pipeline_build_config import DataPipelineBuildConfig
from backend.core.engines.datasets.store import DatasetStore, safe_filename
from backend.core.features.data_pipelines import engine, graph, writer
from backend.core.features.data_pipelines.context import control_checkpoint, make_context
from backend.core.features.data_pipelines.generator_refs import referenced_secrets
from backend.core.features.data_pipelines.steps.output import OutputSettings

logger = logging.getLogger(__name__)

PLANNING_SHARE = 30.0
GENERATED_FOLDER = ".generated"  # a dot name: safe_filename never makes one, so no dataset folder clashes
WRITING_END = 99.0

Report = Callable[..., None]  # report(progress, message, metrics=None)


def generation_cost(node_stats: dict[str, dict[str, Any]]) -> float | None:
    """What the build's model calls cost (the generator steps' ``generation.cost``); None when none called a model."""
    costs = [
        float(generation.get("cost") or 0.0)
        for stats in node_stats.values()
        if (generation := (stats.get("metrics") or {}).get("generation"))
    ]
    return round(sum(costs), 6) if costs else None


def _generator_secrets(config: DataPipelineBuildConfig) -> tuple[dict[str, str], dict[str, str]]:
    """The secrets the build's generators reference, as ``with_secrets`` resolved them for this step (it read them
    through the secret store before the handler started, and failed the step on a denied one)."""
    from backend.core.tenancy.secrets.runtime import step_secret

    values: dict[str, str] = {}
    reasons: dict[str, str] = {}
    for name in referenced_secrets(config.generators):
        try:
            values[name] = step_secret(name)
        except KeyError as exc:
            reasons[name] = str(exc.args[0]) if exc.args else "not resolved for this step"
    return values, reasons


def build_dataset(
    config: DataPipelineBuildConfig,
    *,
    execution_id: str | None,
    datasets: DatasetStore,
    control: Callable[[], str | None],
    report: Report,
) -> dict[str, Any]:
    """Build the pipeline revision in ``config``; returns the new dataset's id, name, version, path and row counts."""
    document = config.document
    output_id = graph.check_runnable(document)
    checkpoint = control_checkpoint(control)
    titles = {node_id: node.get("title") or node_id for node_id, node in graph.nodes_by_id(document).items()}

    steps_done = 0

    def planned(done: int, total: int, node_id: str) -> None:
        nonlocal steps_done
        steps_done = done
        report(PLANNING_SHARE * done / total, f"{titles[node_id]}: done ({done}/{total} steps)")

    def in_step(node_id: str, fraction: float, message: str) -> None:
        total = max(1, len(titles))
        report(PLANNING_SHARE * (steps_done + min(max(fraction, 0.0), 1.0)) / total, f"{titles[node_id]}: {message}")

    secrets, secret_errors = _generator_secrets(config)

    dataset_id, folder = datasets.new_folder()
    # Files steps generate (a generator step's images) go beside the content and are removed once it is written.
    work_dir = folder / GENERATED_FOLDER
    try:
        ctx = make_context(
            config.project_id,
            datasets,
            checkpoint,
            sample_rows=None,
            generators=config.generators,
            work_dir=work_dir,
            secrets=secrets,
            secret_errors=secret_errors,
            progress=in_step,
        )
        run = engine.run_graph(document, output_id, ctx, on_step=planned, fuse=bool(document.get("fuse")))
        if run.error is not None:
            raise run.error
    except BaseException:
        datasets.discard(dataset_id)
        raise
    rows = run.rows(output_id)
    output_node = graph.nodes_by_id(document)[output_id]
    settings = graph.step_of(output_node).parse(output_id, output_node.get("settings"))
    if not isinstance(settings, OutputSettings):
        datasets.discard(dataset_id)
        raise TypeError("The output step's settings are not OutputSettings")

    def wrote(done: int, total: int) -> None:
        report(PLANNING_SHARE + (WRITING_END - PLANNING_SHARE) * done / total, f"Wrote {done:,} of {total:,} rows")

    produced_by = {
        "execution_id": execution_id,
        "pipeline_id": config.pipeline_id,
        "pipeline_name": config.pipeline_name,
        "revision": str(config.revision),
        "kind": config.producer_kind,
        "synthetic_rows": sum(1 for row in rows if row.variant == "synthetic"),
    }
    try:
        content = folder / safe_filename(settings.dataset.strip())  # beside the store's meta.json, like an upload
        content.mkdir()
        path, manifest = writer.write_dataset(rows, settings, content, output_id, checkpoint, wrote)
        shutil.rmtree(work_dir, ignore_errors=True)
        manifest.update(
            {
                "name": settings.dataset.strip(),
                "produced_by": produced_by,
                "built_at": datetime.now(UTC).isoformat(),
                "node_stats": engine.node_stats(run, None),
            }
        )
        writer.write_manifest(content, manifest)
        meta = datasets.register(dataset_id, settings.dataset.strip(), path, config.project_id, produced_by)
    except BaseException:
        datasets.discard(dataset_id)
        raise
    version = next((m.get("version") for m in datasets.list(config.project_id) if m["id"] == dataset_id), None)
    logger.info("Data pipeline %s r%s wrote dataset %s %s", config.pipeline_id, config.revision, meta["name"], version)
    return {
        "dataset_id": dataset_id,
        "dataset_name": meta["name"],
        "dataset_version": version,
        "output_path": meta["path"],
        "rows": len(rows),
        "splits": manifest["splits"],
        "node_stats": manifest["node_stats"],
    }
