"""
Wire each step's inputs to what earlier steps produced.

Before a step runs, every input field of its job is resolved:

* ``@stage:<stage_id>:<output>``  the named output of that step
* empty                           the nearest upstream step that produced
                                  the right kind of artifact (data, tokenizer,
                                  model), so a plain chain just works
* anything else                   a literal path / model name, kept as is;
                                  a path must lie under RUNTIME_PATH or an
                                  INPUT_PATH_ROOTS folder (ISS-0027) and must
                                  not be a platform file (ISS-0416)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.utils.artifact_refs import parse_artifact_ref, retarget_artifact_ref

if TYPE_CHECKING:
    from backend.core.engines.runs.models import Pipeline, PipelineNode

logger = logging.getLogger(__name__)

PLUGIN_STAGE = "plugin_stage"  # the node and job type of every plugin stage (plugin_stages.PLUGIN_STAGE_NODE_TYPE)

# What each node type produces: kind -> key in the step's result.
NODE_OUTPUTS: dict[str, dict[str, str]] = {
    "data_ingestion": {"data": "output_path", "raw_data": "output_path"},
    "data_processing": {"data": "output_path", "clean_data": "output_path"},
    "tokenization": {"tokenizer": "output_path"},
    "featurize": {"data": "output_path", "clean_data": "output_path", "tokenizer": "tokenizer_path",
                  "normalization": "normalization_path"},
    "model_training": {"model": "model_path", "data": "dataset_path"},
    "model_finetuning": {"model": "model_path", "finetuned_model": "model_path", "reward_model": "reward_model_path"},
    "optimization": {"model": "model_path", "optimized_model": "model_path"},
    "model_evaluation": {"report": "report_path"},
    "model_deployment": {"endpoint": "endpoint"},
    "batch_inference": {"predictions": "output_path"},
    "model_graph": {"model_graph": "model_graph"},
    "data_pipeline": {"data": "output_path", "clean_data": "output_path"},
    "release": {"model": "released_model"},
    "wait_for_labels": {"data": "output_path", "clean_data": "output_path"},
}

# Builder output names (pipelineStages.js `produces[].kind`) -> generic kind.
KIND_ALIASES = {"raw_data": "data", "clean_data": "data", "finetuned_model": "model",
                "optimized_model": "model"}

# Inputs whose form field (stage_catalog) has another name than the job's: stage -> {form name: job name}. The job
# builder and the inputs shown on the canvas both read it (ISS-0619).
FORM_NAMES: dict[str, dict[str, str]] = {
    "tokenization": {"corpus_path": "dataset_path"},
    "finetuning": {"base_model": "model_path", "dataset": "dataset_path"},
    "optimization": {"input_model": "input_model_path"},
}

# Input fields per job type: (attribute path on the job, kind, required)
INPUT_FIELDS: dict[str, list[tuple[str, str, bool]]] = {
    "data_processing": [("config.input_path", "data", True)],
    "tokenization": [("config.dataset_path", "data", True)],
    "featurize": [("config.dataset_path", "data", True)],
    "training": [("dataset_config.dataset_path", "data", True),
                 ("config.tokenizer_path", "tokenizer", False),
                 ("config.normalization_path", "normalization", False),
                 ("config.graph_artifact", "model_graph", False),
                 ("config.teacher_model", "model", False),
                 ("config.autoencoder", "model", False),
                 ("config.second_autoencoder", "model", False)],
    "finetuning": [("base_model_config.model_path", "model", False),
                   ("config.reward_model", "reward_model", False),
                   ("dataset_config.dataset_path", "data", True)],
    "optimization": [("config.input_model_path", "model", True),
                     ("config.dataset_path", "data", False)],
    "evaluation": [("config.model_path", "model", True), ("config.dataset_path", "data", True)],
    "deployment": [("config.model_path", "model", True)],
    "batch_inference": [("config.model_path", "model", True), ("config.dataset_path", "data", True)],
    "release": [("config.model_path", "model", True)],
    "dataset_publish": [("config.dataset_path", "data", True)],
}

# Inputs that count only under some settings: without this, any training step after another one would list that step's
# model as an input it never reads.
ACTIVE_FIELDS: dict[str, Callable[[Any], bool]] = {
    "config.teacher_model": lambda job: job.config.distillation in ("logits", "features"),
    "config.autoencoder": lambda job: job.config.latent_space,
    # the multimodal token programs (training.programs.MULTIMODAL_PROGRAMS, not imported here: it loads torch)
    "config.second_autoencoder": lambda job: job.config.latent_space and job.config.graph_task.startswith("multimodal_"),
}

# Kept for callers that still import it (pipelineStages.js produces keys).
STAGE_OUTPUT_KEYS = {
    "data_collection": {"raw_data": "output_path"},
    "preprocessing": {"clean_data": "output_path"},
    "tokenization": {"tokenizer": "output_path"},
    "featurize": {"clean_data": "output_path"},
    "training": {"model": "model_path"},
    "finetuning": {"finetuned_model": "model_path", "reward_model": "reward_model_path"},
    "optimization": {"optimized_model": "model_path"},
    "deployment": {"endpoint": "endpoint"},
    "batch_inference": {"predictions": "output_path"},
    "model_graph": {"model_graph": "model_graph"},
    "wait_for_labels": {"clean_data": "output_path"},
}


# A setting under which a step reads no such input at all: job type -> {input path: setting}.
UNUSED_WITH: dict[str, dict[str, str]] = {
    "evaluation": {
        "config.model_path": "score_predictions",  # the dataset is a predictions file, scored as it is
        "config.dataset_path": "benchmark",  # a benchmark brings its own questions
    },
}


class ArtifactResolutionError(ValueError):
    pass


# Inputs that are always paths but are not wired from upstream steps.
PATH_ONLY_FIELDS: dict[str, list[str]] = {
    "training": ["config.resume_from"],
}
PATH_ONLY_KIND = "checkpoint"  # the artifact kind recorded for a PATH_ONLY_FIELDS input's content hash


def _looks_like_path(value: str) -> bool:
    """A literal that names a file or folder, as opposed to a hub model name such as ``org/model``."""
    return value.startswith(("/", "./", "../", "~")) or os.path.isabs(value) or os.path.exists(value)


def allowed_input_roots() -> list[Path]:
    from backend.core.platform.config import settings

    return [Path(settings.RUNTIME_PATH).resolve(), *(Path(p).expanduser().resolve() for p in settings.INPUT_PATH_ROOTS)]


def private_runtime_paths() -> tuple[list[Path], Path | None]:
    """Platform files that no step may read (ISS-0416): the folders of the secrets key, the settings and other
    config, the logs, temporary files (previews and imports of every project), plugin code and project bundles; and
    the SQLite run database, if that is the run store."""
    from backend.core.platform.config import settings

    # Path() throughout: tests and some callers set these settings as strings. The key folder is the one of
    # tenancy.secrets.crypto.key_file and the database the default of platform.database.base.default_url.
    runtime = Path(settings.RUNTIME_PATH)
    folders = [runtime / "keys", Path(settings.USER_CONFIG_PATH), Path(settings.LOG_PATH), Path(settings.TEMP_PATH),
               runtime / "plugins", runtime / "bundles"]
    url = settings.RUN_STORE_URL or f"sqlite+aiosqlite:///{runtime / 'runs.db'}"
    database = Path(url.split(":///", 1)[1]).resolve() if url.startswith("sqlite") and ":///" in url else None
    return [p.expanduser().resolve() for p in folders], database


def is_private_runtime_path(target: Path) -> bool:
    """Whether the resolved ``target`` is, lies in, or contains a platform folder or the run database; the database
    also covers its sibling files by name (``runs.db-wal``, ``runs.db.migrate.lock``, backups)."""
    folders, database = private_runtime_paths()
    for private in [*folders, *([database] if database else [])]:
        if target == private or target.is_relative_to(private) or private.is_relative_to(target):
            return True
    return database is not None and target.parent == database.parent and target.name.startswith(database.name)


def check_input_path(value: str, field: str = "input") -> None:
    """Refuse a literal path outside the runtime folder and the configured input roots (ISS-0027), or one that is,
    lies in, or contains a platform file of the runtime folder (ISS-0416)."""
    from backend.core.platform.config import settings

    if not settings.INPUT_PATH_CHECK or not value or not _looks_like_path(value):
        return
    target = Path(value).expanduser().resolve()  # follows symlinks, so a link cannot point outside
    roots = allowed_input_roots()
    if not any(target == root or target.is_relative_to(root) for root in roots):
        raise ArtifactResolutionError(
            f"'{field}' points to {value}, outside the folders steps may read ({', '.join(map(str, roots))}). "
            "Upload the data on the Datasets page, or add its folder to INPUT_PATH_ROOTS in backend/.env")
    if is_private_runtime_path(target):
        raise ArtifactResolutionError(
            f"'{field}' points to {value}, which is or holds platform files no step may read (secrets key, "
            "settings, logs, temporary files, run history, plugins or bundles). Use a dataset or a run output instead")


# Where each stage writes when the user names a folder; must stay under RUNTIME_PATH (ISS-0043).
OUTPUT_FIELDS: dict[str, list[str]] = {
    "data_processing": ["config.output_path"],
    "tokenization": ["config.output_path"],
    "featurize": ["config.output_path"],
    "training": ["config.output_model_path"],
    "finetuning": ["config.output_model_path"],
    "optimization": ["config.output_model_path"],
    "batch_inference": ["config.output_path"],
}


def input_project(target: Path) -> str | None:
    """The project the resolved ``target`` belongs to: from its project output folder, or from the record of the
    uploaded dataset it lies in; None when neither says (older outputs, which the run registry covers at submit)."""
    from backend.core.engines.datasets.store import DatasetError, default_dataset_store
    from backend.core.tenancy.projects import path_project, project_of

    owner = path_project(target)
    if owner is not None:
        return owner
    store = default_dataset_store()
    uploads = store.root.resolve()
    if target.is_relative_to(uploads) and target != uploads:
        try:
            return project_of(store.get(target.relative_to(uploads).parts[0]))
        except DatasetError:
            return None
    return None


def check_input_project(value: str, field: str, project_id: str | None) -> None:
    """Refuse a literal path that belongs to another project than the step's (ISS-0416). It runs for every step,
    whichever route created it, since single jobs run as one-step pipelines."""
    from backend.core.platform.config import settings

    if not settings.INPUT_PATH_CHECK or not project_id or not value or not _looks_like_path(value):
        return
    owner = input_project(Path(value).expanduser().resolve())
    if owner is not None and owner != project_id:
        raise ArtifactResolutionError(f"'{field}' points to {value}, which belongs to another project")


def check_output_path(value: str, field: str = "output") -> None:
    """Refuse an output folder outside the runtime folder (ISS-0043); symlinks of existing parents are followed."""
    from backend.core.platform.config import settings

    if not settings.INPUT_PATH_CHECK or not value:
        return
    target = Path(value).expanduser().resolve()
    root = Path(settings.RUNTIME_PATH).resolve()
    if not (target == root or target.is_relative_to(root)):
        raise ArtifactResolutionError(
            f"'{field}' writes to {value}, outside the runtime folder {root}. Leave it empty to use the default "
            "folder, or choose one under the runtime folder")


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part, None) if not isinstance(obj, dict) else obj.get(part)
        if obj is None:
            return None
    return obj


def _set(obj: Any, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for part in parents:
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    if isinstance(obj, dict):
        obj[last] = value
    else:
        setattr(obj, last, value)


def _node_type(node: PipelineNode) -> str:
    return getattr(node.type, "value", str(node.type))


def _output_of(node: PipelineNode, kind: str) -> str | None:
    result = (node.metadata or {}).get("output") or {}
    if not isinstance(result, dict):
        return None
    if _node_type(node) == PLUGIN_STAGE:  # a plugin's stage keeps what it made under each kind (D27 §5)
        found = result.get(kind) or result.get(KIND_ALIASES.get(kind, kind))
        return found if isinstance(found, str) and found else None
    outputs = NODE_OUTPUTS.get(_node_type(node), {})
    key = outputs.get(kind) or outputs.get(KIND_ALIASES.get(kind, kind))
    value = result.get(key) if key else None
    return value if isinstance(value, str) and value else None


def _stored_uri(pipeline: Any, ref_id: str | None, ancestors: list[str], value: str) -> str | None:
    """The object-store URI of the upstream output whose local path is ``value``, if it was uploaded."""
    for nid in ([ref_id] if ref_id else []) + ancestors:
        node = pipeline.nodes.get(nid)
        result = (node.metadata or {}).get("output") if node is not None else None
        if not isinstance(result, dict) or not isinstance(result.get("artifacts"), dict):
            continue
        for key, uri in result["artifacts"].items():
            if result.get(key) == value and isinstance(uri, str):
                return uri
    return None


def _ancestors_nearest_first(pipeline: Pipeline, node_id: str) -> list[str]:
    seen: set[str] = set()
    order: list[str] = []
    frontier = [node_id]
    while frontier:
        nxt: list[str] = []
        for nid in frontier:
            for dep in pipeline.get_dependencies(nid):
                if dep not in seen:
                    seen.add(dep)
                    order.append(dep)
                    nxt.append(dep)
        frontier = nxt
    return order


def input_fields(job: Any) -> list[tuple[str, str, bool]]:
    """(path, kind, required) of the settings a job takes from upstream steps."""
    job_type = getattr(getattr(job, "job_type", None), "value", getattr(job, "job_type", None))
    if job_type == PLUGIN_STAGE:  # the inputs a plugin's stage declared, copied into its job (D27 §5)
        return [(f"config.settings.{i.field}", i.kind, i.required) for i in job.config.inputs]
    return INPUT_FIELDS.get(job_type or "", [])


def set_input(job: Any, kind: str, value: str, field: str | None = None) -> None:
    """Put ``value`` in the job's input of ``kind`` (or in ``field``, when a job takes several of that kind)."""
    paths = [path for path, of, _ in input_fields(job) if of == kind and (field is None or path.endswith(f".{field}"))]
    if not paths:
        wanted = f"setting {field!r}" if field else "input"
        raise ArtifactResolutionError(f"The step has no {wanted} that takes a {kind}")
    _set(job, paths[0], value)


def retarget_inputs(job: Any, ids: dict[str, str]) -> None:
    """Point the job's ``@stage:`` references at the steps ``ids`` names."""
    for path, _, _ in input_fields(job):
        value = _get(job, path)
        renamed = retarget_artifact_ref(value, ids)
        if renamed != value:
            _set(job, path, renamed)


def resolve_job_inputs(job: Any, pipeline: Pipeline, node_id: str) -> dict[str, str]:
    """Fill the job's input fields in place; returns {field: value} that were set. Also lists every input field with
    its kind in ``job.metadata["hash_inputs"]`` for the content hashes of ``storage.step_artifacts.hash_inputs``."""
    job_type = getattr(getattr(job, "job_type", None), "value", getattr(job, "job_type", None))
    fields = input_fields(job)
    ancestors = _ancestors_nearest_first(pipeline, node_id)
    # The project the run stamped on the job (orchestrator); None for a job run outside the orchestrator.
    project = (getattr(job, "metadata", None) or {}).get("project_id")
    resolved: dict[str, str] = {}
    unused = UNUSED_WITH.get(job_type or "", {})
    for path, kind, required in fields:
        if path in unused and getattr(job.config, unused[path], False):
            continue
        if not ACTIVE_FIELDS.get(path, lambda _: True)(job):
            continue
        try:
            current = _get(job, path)
        except (AttributeError, KeyError, TypeError):
            logger.debug("Job has no input field %s", path, exc_info=True)
            continue
        ref = parse_artifact_ref(current)
        value: str | None = None
        if ref:
            source = pipeline.nodes.get(ref.stage_id)
            if source is not None:
                value = _output_of(source, ref.output_key) or _output_of(source, kind)
                if value is None:
                    raise ArtifactResolutionError(
                        f"Input '{path}' refers to step '{source.name}', which has no "
                        f"'{ref.output_key}' output (has it finished?)")
            else:
                logger.info("Reference %s is not part of this pipeline; using the nearest upstream %s",
                            current, kind)
        elif current:
            check_input_path(str(current), path)
            check_input_project(str(current), path, project)
            continue  # literal path or model name
        source_id = ref.stage_id if ref and ref.stage_id in pipeline.nodes else None
        if value is None:
            for anc in ancestors:
                value = _output_of(pipeline.nodes[anc], kind)
                if value:
                    source_id = anc
                    break
        if value is None:
            if required:
                raise ArtifactResolutionError(
                    f"No input for '{path}': connect a step that produces {kind} before this one, "
                    f"or set a path in its settings")
            continue
        _set(job, path, value)
        resolved[path] = value
        if source_id and isinstance(getattr(job, "metadata", None), dict):  # which step made it (a release links to it)
            job.metadata.setdefault("input_nodes", {})[path] = source_id
        stored = _stored_uri(pipeline, ref.stage_id if ref else None, ancestors, value)
        meta = getattr(job, "metadata", None)
        if stored and isinstance(meta, dict):  # a worker without the file downloads it from the store (d16 §8)
            meta.setdefault("input_artifacts", {})[path] = stored
    for path in PATH_ONLY_FIELDS.get(job_type or "", []):
        current = getattr(getattr(job, "config", None), path.removeprefix("config."), None)
        if current:
            check_input_path(str(current), path)
            check_input_project(str(current), path, project)
    meta = getattr(job, "metadata", None)
    if isinstance(meta, dict):  # the storage hook hashes these once they are local (ISS-0093)
        meta["hash_inputs"] = {
            **{path: kind for path, kind, _ in fields},
            **{path: PATH_ONLY_KIND for path in PATH_ONLY_FIELDS.get(job_type or "", [])},
        }
    for path in OUTPUT_FIELDS.get(job_type or "", []):
        current = getattr(getattr(job, "config", None), path.removeprefix("config."), None)
        if current:
            check_output_path(str(current), path)
    return resolved


def resolve_artifact_refs(config: dict[str, Any], stage_configs: dict[str, Any],
                          node_outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Resolve refs in a plain dict from {stage_id: outputs} (single-stage runs)."""
    out = {}
    for key, value in config.items():
        ref = parse_artifact_ref(value)
        if not ref:
            out[key] = value
            continue
        upstream = node_outputs.get(ref.stage_id) or {}
        for k in ("model_path", "output_path", "endpoint"):
            if k in upstream:
                out[key] = upstream[k]
                break
        else:
            raise ArtifactResolutionError(f"Cannot resolve {value!r}: step {ref.stage_id!r} has no output yet")
    return out
