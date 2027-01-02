"""Re-run a recorded run: the pipeline document a retry, a resume or a deterministic re-run starts (ISS-0256).

A run's snapshot keeps its steps (settings, dependencies, status, outputs) and, for runs started since ISS-0256, the
``definition`` that was submitted. ``rerun_document`` turns that into a pipeline document for ``POST /pipelines/execute``'s
engine. Steps that finished and whose outputs are still on disk are *reused*: they stay in the document, marked completed
with the old outputs, and the executor does not run them again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from backend.common.enums import NodeType
from backend.core.pipeline.engine.artifact_resolver import OUTPUT_FIELDS
from backend.core.pipeline.engine.plugin_stages import PLUGIN_STAGE_NODE_TYPE
from backend.core.pipeline.engine.run_insights import GRAPH_CHECKPOINT_FILE, HF_CHECKPOINT_RE, training_step

REUSED_KEY = "reused"  # node.metadata key: {"execution_id": ..., "outputs": {...}, "summary": ...}
SEEDED_STAGES = ("training", "finetuning")
DEFAULT_SEED = 42

# Stage id (a step's ``type`` in a pipeline document) -> the backend node type; the inverse names a stored step's stage.
STAGE_NODE_TYPES: dict[str, str] = {
    "data_collection": NodeType.DATA_INGESTION.value,
    "preprocessing": NodeType.DATA_PROCESSING.value,
    "tokenization": NodeType.TOKENIZATION.value,
    "featurize": NodeType.FEATURIZE.value,
    "training": NodeType.MODEL_TRAINING.value,
    "finetuning": NodeType.MODEL_FINETUNING.value,
    "evaluation": NodeType.MODEL_EVALUATION.value,
    "optimization": NodeType.OPTIMIZATION.value,
    "deployment": NodeType.MODEL_DEPLOYMENT.value,
    "batch_inference": NodeType.BATCH_INFERENCE.value,
    "model_graph": NodeType.MODEL_GRAPH.value,
    "data_pipeline": NodeType.DATA_PIPELINE.value,
    "release": NodeType.RELEASE.value,
    "dataset_publish": NodeType.DATASET_PUBLISH.value,
    "wait_for_labels": NodeType.WAIT_FOR_LABELS.value,
}
_STAGE_BY_NODE_TYPE = {v: k for k, v in STAGE_NODE_TYPES.items()}


# Output folders the run recorded in a step's settings: a re-run makes its own instead of overwriting the first run's
# (one the author typed into the document is kept: it is in the ``definition``).
_RECORDED_ONLY = {path.removeprefix("config.") for paths in OUTPUT_FIELDS.values() for path in paths}


class RerunError(ValueError):
    """The request cannot be applied to this run (unknown step, step without checkpoints, ...)."""


def stage_of(node_type: str, settings: dict[str, Any] | None = None) -> str:
    """The stage id of a stored step: a plugin stage's step keeps it in its job config (``config.stage``)."""
    if node_type == PLUGIN_STAGE_NODE_TYPE and settings and settings.get("stage"):
        return str(settings["stage"])
    return _STAGE_BY_NODE_TYPE.get(node_type, node_type)


def _edges(snapshot: dict[str, Any], steps: list[dict[str, Any]]) -> list[tuple[str, str]]:
    stored = (snapshot.get("definition") or {}).get("edges") or []
    pairs = [
        (str(e["source"]), str(e["target"]))
        for e in stored
        if isinstance(e, dict) and e.get("source") and e.get("target")
    ]
    if pairs:
        return pairs
    return [(str(dep), str(s["node_id"])) for s in steps for dep in s.get("depends_on") or []]


def _descendants(start: set[str], edges: list[tuple[str, str]]) -> set[str]:
    found = set(start)
    grew = True
    while grew:
        grew = False
        for source, target in edges:
            if source in found and target not in found:
                found.add(target)
                grew = True
    return found


def recorded_seed(snapshot: dict[str, Any]) -> int:
    """The seed the run's training step used; the config default when the run recorded none."""
    step = training_step(snapshot)
    seed = (step or {}).get("settings", {}).get("seed") if step else None
    return seed if isinstance(seed, int) and not isinstance(seed, bool) else DEFAULT_SEED


def _settings(step: dict[str, Any], defined: Mapping[str, Any] | None) -> dict[str, Any]:
    """The step's settings: what the run recorded for it, under what the submitted document said."""
    recorded = {k: v for k, v in (step.get("settings") or {}).items() if k not in _RECORDED_ONLY}
    if step.get("type") == PLUGIN_STAGE_NODE_TYPE:  # its job config wraps the stage's own settings (D27 §5)
        recorded = dict(recorded.get("settings") or {})
    return {**recorded, **((defined or {}).get("config") or {})}


def _reusable(step: dict[str, Any], path_exists: Callable[[str], bool]) -> bool:
    if step.get("status") != "completed":
        return False
    paths = [v for v in (step.get("outputs") or {}).values() if isinstance(v, str) and v.startswith("/")]
    return all(path_exists(p) for p in paths)


def checkpoint_output_dir(checkpoint: dict[str, Any]) -> str | None:
    """The training output folder a checkpoint (``scan_checkpoints`` entry) lives in: the folder ``resume_from`` takes.
    A stopped step records no outputs, so the folder is read from the checkpoint itself."""
    uri = checkpoint.get("uri")
    if not isinstance(uri, str) or not uri:
        return None
    path = Path(uri)
    if (path / GRAPH_CHECKPOINT_FILE).is_file():
        return str(path)  # a graph's best-k copy: the graph trainer resumes from the checkpoint.pt in that folder
    return str(path.parent.parent if HF_CHECKPOINT_RE.match(path.name) else path.parent)


def rerun_document(
    snapshot: dict[str, Any],
    *,
    overrides: Mapping[str, Mapping[str, Any]],
    deterministic: bool,
    reuse_completed_steps: bool,
    resume_node: str | None,
    resume_dir: str | None,
    path_exists: Callable[[str], bool],
) -> dict[str, Any]:
    """The pipeline document that re-runs ``snapshot``'s run.

    Which steps run again: ``resume_node`` and what depends on it; else every step that did not complete, with what
    depends on it (all steps when everything completed); always the steps with ``overrides`` and what depends on them.
    ``reuse_completed_steps=False`` runs every step. ``deterministic`` pins the seed of training and fine-tuning steps
    to the recorded one. ``resume_dir`` (the output folder of a stopped training step) continues ``resume_node``."""
    steps = [s for s in snapshot.get("steps") or [] if isinstance(s, dict) and s.get("node_id")]
    definition = snapshot.get("definition") or {}
    repeats = definition.get("repeats") or []
    if repeats:  # the rounds after the first are made again by the run itself (D29 §11)
        steps = [s for s in steps if int((s.get("repeat") or {}).get("round", 1)) == 1]
    by_id = {str(s["node_id"]): s for s in steps}
    for node_id in [*overrides, *([resume_node] if resume_node else [])]:
        if node_id not in by_id:
            raise RerunError(f"The run has no step {node_id!r}")
    edges = _edges(snapshot, steps)
    defined = {str(n["id"]): n for n in definition.get("nodes") or [] if isinstance(n, dict)}

    if not reuse_completed_steps:
        again = set(by_id)
    else:
        seeds = {str(resume_node)} if resume_node else {i for i, s in by_id.items() if s.get("status") != "completed"}
        seeds |= set(overrides)
        seeds |= {i for i, s in by_id.items() if not _reusable(s, path_exists)}
        again = _descendants(seeds, edges) if seeds else set(by_id)
    for repeat in repeats:  # a repeat is one step: when any of it runs again, all of it does, from round 1
        members = {str(step) for step in repeat.get("steps") or []}
        if members & again:
            again |= members | (_descendants(members, edges) if edges else set())

    seed = recorded_seed(snapshot)
    nodes: list[dict[str, Any]] = []
    for step in steps:
        node_id = str(step["node_id"])
        stage = stage_of(str(step.get("type") or ""), step.get("settings"))
        node: dict[str, Any] = {"id": node_id, "name": step.get("name") or node_id, "type": stage}
        settings = _settings(step, defined.get(node_id))
        if node_id in again:
            settings.update(overrides.get(node_id, {}))
            if deterministic and stage in SEEDED_STAGES:
                settings["seed"] = seed
            if node_id == resume_node and resume_dir:
                if stage != "training":
                    raise RerunError(f"Step {node_id!r} cannot resume from a checkpoint (only training steps can)")
                settings["resume_from"] = resume_dir
            node["config"] = settings
        else:
            node["config"] = settings
            node["metadata"] = {
                REUSED_KEY: {
                    "execution_id": snapshot.get("execution_id"),
                    "outputs": step.get("outputs") or {},
                    "summary": step.get("summary"),
                    "artifacts": step.get("artifacts") or {},
                }
            }
        gate = (defined.get(node_id) or {}).get("run_if")
        if gate:
            node["run_if"] = gate
        nodes.append(node)
    return {
        "name": snapshot.get("pipeline_name") or "Re-run",
        "nodes": nodes,
        "edges": [{"source": s, "target": t} for s, t in edges],
        **({"repeats": repeats} if repeats else {}),
    }
