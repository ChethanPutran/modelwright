"""Promoting a training checkpoint to a model version (d21 "Checkpoints": "Promote to model").

The checkpoint's weights (and the step's tokenizer, which Hugging Face checkpoints do not hold) are copied to
``<models>/promoted/<execution>/<node>/<checkpoint>/``, so retention can prune the checkpoint later without breaking the
version. The copy becomes the next version of a registered model, and a ``promoted`` lineage edge links it to the
checkpoint and the run that saved it.

A Model Studio graph checkpoint (``checkpoint.pt``) is training state, not a model: it is exported as a graph model folder
made of the step's finished model folder (generated code, graph, preprocessing spec, input reference) with the
checkpoint's weights in place of the final ones (ISS-0137).

With ``ARTIFACT_STORE=s3`` the copy is also uploaded to ``promoted/<execution>/<node>/<checkpoint>`` in the store, so
it outlives the API machine's disk; a second ``promoted`` lineage edge points at that copy. The registered version
keeps the local folder, which the registry, deployment and export screens read.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.runtime.manifest import describe
from backend.core.features.registry.service import ModelRegistry
from backend.core.pipeline.engine.run_insights import GRAPH_CHECKPOINT_FILE, scan_checkpoints
from backend.core.pipeline.engine.run_store import RunStore
from backend.core.platform.storage.artifact_store import ArtifactStoreError, LocalArtifactStore, get_artifact_store

logger = logging.getLogger(__name__)

PROMOTED_DIR = "promoted"
PROMOTED_RELATION = "promoted"
PROMOTED_PATH_PARTS = 4  # promoted/<execution>/<node>/<checkpoint>
# Training state a checkpoint folder holds next to the weights; a model version needs none of it.
TRAINING_STATE_FILES = {"optimizer.pt", "scheduler.pt", "trainer_state.json", "training_args.bin", "scaler.pt"}
TRAINING_STATE_PREFIXES = ("rng_state",)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "added_tokens.json",
)


class CheckpointNotFoundError(LookupError):
    """No checkpoint with that id on disk for the step."""


class CheckpointPromoteError(ValueError):
    """The checkpoint cannot become a model version; the message says why."""


class CheckpointStoreError(RuntimeError):
    """The promoted copy could not be uploaded to the artifact store; nothing was registered."""


def _is_training_state(name: str) -> bool:
    return name in TRAINING_STATE_FILES or name.startswith(TRAINING_STATE_PREFIXES)


def copy_checkpoint(checkpoint_dir: Path, output_dir: Path | None, destination: Path) -> Path:
    """Copy a checkpoint's model files (not its optimizer or RNG state) and the step's tokenizer to ``destination``."""
    if destination.exists():
        return destination  # promoted before: the copy is already there
    staging = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(checkpoint_dir, staging, ignore=lambda _dir, names: [n for n in names if _is_training_state(n)])
    if output_dir is not None:
        for name in TOKENIZER_FILES:
            source = output_dir / name
            if source.is_file() and not (staging / name).exists():
                shutil.copy2(source, staging / name)
    staging.replace(destination)
    return destination


# What the trainer leaves in a graph step's folder besides the model: its resume point and the best-k copies.
GRAPH_TRAINING_STATE = {GRAPH_CHECKPOINT_FILE, "checkpoints", graph_runtime.WEIGHTS_FILE}


def graph_checkpoint_file(source: Path) -> Path | None:
    """The ``checkpoint.pt`` a graph checkpoint entry names (the file, or a best-k copy's folder); None for others."""
    if source.name == GRAPH_CHECKPOINT_FILE:
        return source
    inside = source / GRAPH_CHECKPOINT_FILE
    return inside if inside.is_file() else None


def checkpoint_weights(state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The weights a graph checkpoint is served with, and which they are: the EMA average when the run kept one (the
    trainer serves the averaged weights too), else the training weights."""
    weights: dict[str, Any] = state["model"]
    shadow = (state.get("ema") or {}).get("shadow") or {}
    if shadow:
        averaged = {k.removeprefix("module."): v for k, v in shadow.items()}
        if set(averaged) == set(weights):
            return averaged, "ema"
        logger.warning("The checkpoint's weight average does not match its model; promoting the training weights")
    return weights, "training"


def export_graph_checkpoint(
    checkpoint_file: Path, model_dir: Path, destination: Path, checkpoint: dict[str, Any]
) -> Path:
    """A servable graph model at ``destination``: ``model_dir``'s files with the checkpoint's weights.

    Raises ``CheckpointPromoteError`` when the step left no finished model folder or the checkpoint was made from a
    different revision of the graph."""
    import torch
    from safetensors.torch import save_file

    if destination.exists():
        return destination  # promoted before
    if not describe(model_dir).is_graph:
        raise CheckpointPromoteError(
            "The step did not finish writing its model (no spec.json or model.py), so its preprocessing is unknown; "
            "resume the run from this checkpoint and promote a checkpoint of that run"
        )
    state = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    trained = graph_runtime.read_json(model_dir / "metrics.json")
    if trained.get("graph_revision") and state.get("graph_revision") != trained["graph_revision"]:
        raise CheckpointPromoteError("The checkpoint was made from a different revision of the graph than the step's model")
    staging = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(model_dir, staging, ignore=lambda folder, names: (
        [n for n in names if n in GRAPH_TRAINING_STATE] if Path(folder) == model_dir else []))
    weights, kind = checkpoint_weights(state)
    save_file({k: v.contiguous() for k, v in weights.items()}, str(staging / graph_runtime.WEIGHTS_FILE))
    trained.update({
        "metrics": checkpoint.get("metrics") or {},
        "promoted_from": {
            "checkpoint": checkpoint.get("id"), "epoch": state.get("epoch"), "step": state.get("step"), "weights": kind,
        },
    })
    (staging / "metrics.json").write_text(json.dumps(trained, indent=2, default=str), encoding="utf-8")
    staging.replace(destination)
    return destination


def promoted_from(model_uri: str) -> dict[str, str] | None:
    """The run, step and checkpoint a promoted copy came from (``.../promoted/<execution>/<node>/<checkpoint>``, a
    local folder or a store URI); None for any other model."""
    parts = model_uri.rstrip("/").split("/")
    if len(parts) < PROMOTED_PATH_PARTS or parts[-PROMOTED_PATH_PARTS] != PROMOTED_DIR:
        return None
    return {"execution_id": parts[-3], "node_id": parts[-2], "checkpoint_id": parts[-1]}


def store_promoted_copy(copied: Path, execution_id: str, node_id: str, checkpoint_id: str) -> str | None:
    """Upload the promoted copy to the object store; None when artifacts stay on local disk."""
    store = get_artifact_store()
    if isinstance(store, LocalArtifactStore):
        return None
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        return store.put(copied, f"{PROMOTED_DIR}/{execution_id}/{node_id}/{checkpoint_id}")
    except (ArtifactStoreError, BotoCoreError, ClientError, OSError) as exc:
        raise CheckpointStoreError(f"Uploading the promoted copy to the artifact store failed: {exc}") from exc


def find_checkpoint(step: dict[str, Any], checkpoint_id: str) -> dict[str, Any]:
    """The step's checkpoint ``checkpoint_id`` on disk; raises ``CheckpointNotFoundError``."""
    found = next((c for c in scan_checkpoints(step) if c["id"] == checkpoint_id), None)
    if found is None or not found.get("uri"):
        raise CheckpointNotFoundError(checkpoint_id)
    return found


async def promote_checkpoint(
    *,
    snapshot: dict[str, Any],
    step: dict[str, Any],
    checkpoint_id: str,
    model_name: str,
    note: str | None,
    user: str,
    models_root: Path,
    registry: ModelRegistry,
    run_store: RunStore,
) -> dict[str, Any]:
    """Copy the checkpoint, register it as the next version of ``model_name`` and record the lineage edge.

    Raises ``CheckpointNotFoundError``, ``CheckpointPromoteError`` or the registry's not-found error."""
    project_id = str(snapshot.get("project_id") or "default")
    execution_id = str(snapshot["execution_id"])
    node_id = str(step["node_id"])
    checkpoint = await asyncio.to_thread(find_checkpoint, step, checkpoint_id)
    source = Path(str(checkpoint["uri"]))
    graph_file = graph_checkpoint_file(source)
    await registry.store.get_model(project_id, model_name)  # an unknown model fails before anything is copied
    destination = models_root / PROMOTED_DIR / execution_id / node_id / checkpoint_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    outputs = step.get("outputs") or {}
    output_dir = outputs.get("model_path") or outputs.get("output_path")
    if graph_file is not None:
        # The step's model folder: where its resume point checkpoint.pt sits, or two up from a best-k copy's folder
        # (<model>/checkpoints/checkpoint-<step>/checkpoint.pt).
        model_dir = source.parent if source == graph_file else source.parent.parent
        copied = await asyncio.to_thread(export_graph_checkpoint, graph_file, model_dir, destination, checkpoint)
    else:
        copied = await asyncio.to_thread(copy_checkpoint, source, Path(output_dir) if output_dir else None, destination)
    stored = await asyncio.to_thread(store_promoted_copy, copied, execution_id, node_id, checkpoint_id)
    description = note or f"Checkpoint {checkpoint_id} (step {checkpoint['step']}) of run {execution_id[:8]}"
    version = await registry.add_promoted_version(
        project_id,
        model_name,
        str(copied),
        {"execution_id": execution_id, "node_id": node_id},
        description,
        user,
    )
    await run_store.add_lineage_edge(
        execution_id, node_id, ("checkpoint", str(source)), ("model", str(copied)), PROMOTED_RELATION
    )
    if stored:
        await run_store.add_lineage_edge(
            execution_id, node_id, ("checkpoint", str(source)), ("model", stored), PROMOTED_RELATION
        )
    logger.info(
        "Promoted checkpoint %s of run %s to %s v%s", checkpoint_id, execution_id, model_name, version["version"]
    )
    return version
