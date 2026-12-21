"""Training recipes: saved training configurations with revisions (d21 "TrainingRecipe").

A recipe is the training stage's settings (keys of the stage catalog's ``training`` fields, validated by
``TrainingConfig``) plus what it is bound to: a Model Studio graph or a Hugging Face model, and an uploaded dataset.
Saving changed settings or bindings makes a new revision; the runs started from a recipe are recorded with the revision
they used, so the Runs screen can show where a run came from.

File-backed, like the model-graph store: ``<root>/<recipe id>.json`` per recipe. Plain module: no FastAPI imports.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from backend.core.tenancy.projects import DEFAULT_PROJECT

logger = logging.getLogger(__name__)

RECIPE_ID_PATTERN = re.compile(r"^rc_[0-9a-f]{12}$")
# Settings a recipe binds through its own fields, not through ``settings``.
# ("recipe" and "recipe_revision" are the stage's reference to a recipe, never a setting stored in one.)
BINDING_KEYS = {
    "model_graph", "graph_revision", "graph_artifact", "model_name", "dataset_path", "recipe", "recipe_revision",
    "normalization_path",
}
MAX_REVISIONS_KEPT = 100


class RecipeNotFoundError(LookupError):
    """No recipe with that id (or not in the caller's project)."""


class RecipeError(ValueError):
    """Invalid recipe settings or YAML; the message says what to change."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def training_fields() -> list[dict[str, Any]]:
    """The training stage's catalog fields (basic, then advanced)."""
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    stage = next(s for s in stage_catalog() if s["id"] == "training")
    return [*stage.get("fields", []), *stage.get("advancedFields", [])]


# Keys of a stage that name the recipe or gate the step: structure of the pipeline, never a recipe's setting.
NON_SETTINGS = {"recipe", "recipe_revision", "run_if", "compute_pool", "compute_gpus", "compute_node"}
TRAINING_STAGE = "training"


def stage_fields(stage: str) -> list[dict[str, Any]]:
    """The settings of a stage's catalog fields (basic, then advanced), without inputs wired from other steps and the
    keys that are the pipeline's own (``NON_SETTINGS``). ``RecipeError`` for a stage the catalog does not have."""
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    found = next((s for s in stage_catalog() if s["id"] == stage), None)
    if found is None:
        raise RecipeError(f"Unknown stage {stage!r}")
    fields = [*found.get("fields", []), *found.get("advancedFields", [])]
    return [f for f in fields if f.get("type") != "artifact" and f["key"] not in NON_SETTINGS]


def validate_stage_settings(stage: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Another stage's settings checked against its catalog fields: known keys, a listed option for a select, a number
    inside the field's limits, a boolean for a switch. The catalog (from each stage's config model) stays the one place
    that defines them."""
    if stage == TRAINING_STAGE:
        raise RecipeError("The training stage's settings are the recipe's own settings, not an entry of stages")
    fields = {f["key"]: f for f in stage_fields(stage)}
    unknown = sorted(set(settings) - set(fields))
    if unknown:
        raise RecipeError(f"Unknown {stage} setting(s): {', '.join(unknown)}")
    problems = []
    for key, value in settings.items():
        field = fields[key]
        kind = field.get("type")
        if kind == "select" and field.get("options"):
            allowed = [o.get("value") if isinstance(o, dict) else o for o in field["options"]]
            enabled = [o.get("value") for o in field["options"] if isinstance(o, dict) and not o.get("disabled")]
            if value not in (enabled or allowed):
                problems.append(f"{key}: {value!r} is not one of {', '.join(map(str, enabled or allowed))}")
        elif kind in ("number", "slider"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{key}: must be a number")
            elif (field.get("min") is not None and value < field["min"]) or (
                field.get("max") is not None and value > field["max"]
            ):
                problems.append(f"{key}: {value} is outside {field.get('min')} to {field.get('max')}")
        elif kind in ("boolean", "checkbox") and not isinstance(value, bool):
            problems.append(f"{key}: must be true or false")
    if problems:
        raise RecipeError(f"Invalid {stage} settings: {'; '.join(problems)}")
    return dict(settings)


NODE_KEY = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def split_stage_key(key: str) -> tuple[str, str | None]:
    """``"preprocessing"`` -> (preprocessing, None); ``"preprocessing@prep2"`` -> (preprocessing, prep2): an entry for
    one step of the pipeline (its node id), which wins over the entry for the stage type."""
    stage, _, node = str(key).partition("@")
    return stage, node or None


def validate_stages(stages: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{stage: settings}`` (or ``{"stage@node_id": settings}``) of the stages other than training; empty entries are
    dropped."""
    if not isinstance(stages, dict):
        raise RecipeError("stages must map a stage to its settings")
    out: dict[str, dict[str, Any]] = {}
    for stage, settings in stages.items():
        if not isinstance(settings, dict):
            raise RecipeError(f"The settings of stage {stage!r} must be a mapping")
        if settings:
            name, node = split_stage_key(str(stage))
            if "@" in str(stage) and (node is None or not NODE_KEY.match(node)):
                raise RecipeError(f"{stage!r}: the step id after @ must be letters, digits, _ . or -")
            out[str(stage)] = validate_stage_settings(name, settings)
    return out


def stage_form(stage: str, settings: dict[str, Any]) -> list[dict[str, Any]]:
    """A stage's settings as one editor section from the catalog, keeping the fields that apply (``showWhen``)."""
    fields = stage_fields(stage)
    defaults = {f["key"]: f.get("default") for f in fields}
    rows = []
    for field in fields:
        if not _applies(field, settings, defaults):
            continue
        options = field.get("options")
        rows.append(
            {
                "key": field["key"],
                "label": str(field.get("label", field["key"])),
                "control": CONTROLS.get(str(field.get("type")), "text"),
                "options": [_option(o) for o in options] if options else None,
                "options_url": field.get("optionsUrl") if not options else None,
                "columns": field.get("columns"),
                "options_value": field.get("optionsValue"),
                "options_label": field.get("optionsLabel"),
                "switch_key": None,
                "prefix": None,
                "suffix": None,
                "width": None,
                "decimals": None,
                "default": defaults.get(field["key"]),
            }
        )
    return [{"title": "Settings", "fields": rows, "full_width": False, "chart": None}] if rows else []


def setting_keys() -> set[str]:
    return {f["key"] for f in training_fields()} - BINDING_KEYS


def validate_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Settings checked against the stage catalog's keys and the ``TrainingConfig`` limits."""
    from backend.core.engines.ml.training.config import TrainingConfig

    unknown = sorted(set(settings) - setting_keys())
    if unknown:
        raise RecipeError(f"Unknown training setting(s): {', '.join(unknown)}")
    try:
        TrainingConfig.model_validate(settings)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise RecipeError(f"Invalid training settings: {problems}") from exc
    return dict(settings)


def settings_from_yaml(text: str) -> dict[str, Any]:
    try:
        loaded = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError as exc:
        raise RecipeError(f"The YAML does not parse: {exc}") from exc
    if not isinstance(loaded, dict):
        raise RecipeError("The YAML must be a mapping of setting: value")
    return {str(k): v for k, v in loaded.items()}


def settings_yaml(settings: dict[str, Any]) -> str:
    return str(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True))


def content_hash(settings: dict[str, Any], bindings: dict[str, Any], stages: dict[str, Any] | None = None) -> str:
    """The recipe's content hash. ``stages`` joins the hash only when it holds something, so a recipe saved before
    per-stage settings existed keeps the hash it has."""
    content: dict[str, Any] = {"settings": settings, "bindings": bindings}
    if stages:
        content["stages"] = stages
    canonical = json.dumps(content, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


BINDING_FIELDS = ("model_graph_id", "graph_revision", "model_name", "dataset_id", "dataset_version")


def revision_list(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The revisions kept for a recipe, newest first: number, when it was saved and whether it can be opened (kept in
    full)."""
    entries = [e for e in record.get("revisions") or [] if isinstance(e, dict) and e.get("revision") is not None]
    return [
        {"revision": int(e["revision"]), "saved_at": e.get("saved_at"), "viewable": "settings" in e}
        for e in sorted(entries, key=lambda e: int(e["revision"]), reverse=True)
    ]


def _revision_entry(
    revision: int,
    digest: str,
    saved_at: str,
    settings: dict[str, Any],
    bindings: dict[str, Any],
    stages: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A revision as stored: its hash and, so a pipeline can pin it later (D22 §4.2), its full content."""
    return {
        **({"stages": stages} if stages else {}),
        "revision": revision,
        "sha256": digest,
        "saved_at": saved_at,
        "settings": settings,
        "bindings": {k: bindings.get(k) for k in BINDING_FIELDS},
    }


class RecipeStore:
    """Recipes of all projects under ``root``; every read takes the caller's project."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # The routes run store calls on worker threads: two people saving one recipe (or a run being recorded while it
        # is edited) must not interleave their read-modify-write (ISS-0255).
        self._lock = threading.RLock()

    def _path(self, recipe_id: str) -> Path:
        if not RECIPE_ID_PATTERN.match(recipe_id):
            raise RecipeNotFoundError(recipe_id)
        return self.root / f"{recipe_id}.json"

    def _write(self, record: dict[str, Any]) -> None:
        path = self._path(record["id"])
        tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)

    def get(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        path = self._path(recipe_id)
        try:
            record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise RecipeNotFoundError(recipe_id) from exc
        if record.get("project_id", DEFAULT_PROJECT) != project_id:
            raise RecipeNotFoundError(recipe_id)
        return record

    def get_revision(self, recipe_id: str, project_id: str, revision: int | str | None) -> dict[str, Any]:
        """The recipe as it was at ``revision`` ("latest" or empty = the current one): the record with that revision's
        number, hash, settings and bindings. A revision saved before full content was kept cannot be used."""
        record = self.get(recipe_id, project_id)
        wanted = str(revision).strip() if revision is not None else ""
        if wanted in ("", "latest") or wanted == str(record.get("revision")):
            return record
        try:
            number = int(wanted)
        except ValueError as exc:
            raise RecipeError(f"The recipe revision must be 'latest' or a number, not {wanted!r}") from exc
        entry = next((e for e in record.get("revisions", []) if e.get("revision") == number), None)
        if entry is None:
            raise RecipeError(f"Recipe {recipe_id} has no revision {number} (it is at {record.get('revision')})")
        if "settings" not in entry:
            raise RecipeError(
                f"Revision {number} of recipe {recipe_id} was saved before revisions were kept in full; "
                f"use 'latest' or save the recipe again"
            )
        bindings = entry.get("bindings") or {}
        return {
            **record,
            "current_revision": record.get("revision"),
            "saved_at": entry.get("saved_at"),
            "revision": number,
            "sha256": entry["sha256"],
            "settings": entry["settings"],
            "stages": entry.get("stages") or {},
            **{k: bindings.get(k) for k in BINDING_FIELDS},
        }

    def list(self, project_id: str) -> list[dict[str, Any]]:
        """The project's recipes, most recently saved first."""
        out = []
        for path in self.root.glob("rc_*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("Skipping unreadable recipe file %s", path)
                continue
            if record.get("project_id", DEFAULT_PROJECT) == project_id:
                out.append(record)
        return sorted(out, key=lambda r: str(r.get("updated_at", "")), reverse=True)

    def create(
        self,
        name: str,
        settings: dict[str, Any],
        bindings: dict[str, Any],
        project_id: str,
        stages: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _now()
        digest = content_hash(settings, bindings, stages)
        record = {
            "id": f"rc_{uuid.uuid4().hex[:12]}",
            "project_id": project_id,
            "name": name,
            "revision": 1,
            "sha256": digest,
            "settings": settings,
            "stages": stages or {},
            **{k: bindings.get(k) for k in BINDING_FIELDS},
            "revisions": [_revision_entry(1, digest, now, settings, bindings, stages)],
            "runs": [],
            "created_at": now,
            "updated_at": now,
        }
        self._write(record)
        return record

    def save(
        self,
        recipe_id: str,
        project_id: str,
        name: str,
        settings: dict[str, Any],
        bindings: dict[str, Any],
        stages: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store new settings, bindings and per-stage settings (``None`` keeps the stored ones); a new revision when
        any of them changed."""
        with self._lock:
            record = self.get(recipe_id, project_id)
            stages = record.get("stages") or {} if stages is None else stages
            digest = content_hash(settings, bindings, stages)
            now = _now()
            record["name"] = name
            if digest != record.get("sha256"):
                record["revision"] = int(record.get("revision", 0)) + 1
                record["sha256"] = digest
                record["settings"] = settings
                record["stages"] = stages
                record.update({k: bindings.get(k) for k in BINDING_FIELDS})
                revisions = [
                    *record.get("revisions", []),
                    _revision_entry(record["revision"], digest, now, settings, bindings, stages),
                ]
                record["revisions"] = revisions[-MAX_REVISIONS_KEPT:]
            record["updated_at"] = now
            self._write(record)
            return record

    def delete(self, recipe_id: str, project_id: str) -> dict[str, Any]:
        """Delete a recipe of the project; runs it started are kept. Returns the deleted record."""
        with self._lock:
            record = self.get(recipe_id, project_id)
            self._path(recipe_id).unlink()
            return record

    def add_run(self, recipe_id: str, project_id: str, execution_id: str) -> dict[str, Any]:
        with self._lock:
            record = self.get(recipe_id, project_id)
            record["runs"] = [
                *record.get("runs", []),
                {"execution_id": execution_id, "revision": record["revision"], "started_at": _now()},
            ]
            self._write(record)
            return record

    def origin_of(self, execution_id: str, project_id: str) -> dict[str, Any] | None:
        """``{"kind": "recipe", "recipe_id", ...}`` when one of the project's recipes started the run."""
        for record in self.list(project_id):
            if any(r.get("execution_id") == execution_id for r in record.get("runs", [])):
                return {"kind": "recipe", "recipe_id": record["id"]}
        return None


def edits_since_last_run(record: dict[str, Any]) -> int:
    """Revisions saved after the one the last run used (all of them when it never ran)."""
    runs = record.get("runs") or []
    last = int(runs[-1]["revision"]) if runs else 0
    return max(0, int(record.get("revision", 0)) - last)


# The editor's sections: catalog field keys in the order they are shown. Keys the catalog adds later land in "Other".
FORM_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Model", ("model_type", "graph_task", "target_column", "init")),
    ("Schedule", ("num_epochs", "max_steps", "batch_size", "validation_split", "max_length")),
    ("Optimisation", ("optimizer", "learning_rate", "weight_decay", "scheduler", "warmup_ratio", "grad_clip")),
    ("Stopping and precision", ("early_stopping_patience", "target_metric", "target_op", "target_value", "mixed_precision")),
    ("Checkpoints", ("checkpoint_steps", "save_total_limit", "resume_from")),
    ("Scratch model size", ("n_layer", "n_head", "n_embd")),
)
CONTROLS = {
    "select": "select",
    "number": "number",
    "slider": "number",
    "text": "text",
    "boolean": "switch",
    "checkbox": "switch",
    "multiselect": "multiselect",
}


def _option(option: Any) -> dict[str, Any]:
    if isinstance(option, dict):
        return {
            "value": option.get("value"),
            "label": str(option.get("label", option.get("value"))),
            "description": option.get("note"),
            "available": not option.get("disabled", False),
        }
    return {"value": option, "label": str(option), "description": None, "available": True}


def _applies(field: dict[str, Any], settings: dict[str, Any], defaults: dict[str, Any]) -> bool:
    for key, allowed in (field.get("showWhen") or {}).items():
        if settings.get(key, defaults.get(key)) not in allowed:
            return False
    return True


def recipe_form(settings: dict[str, Any], graph_bound: bool = False) -> list[dict[str, Any]]:
    """The training settings as the editor's sections, from the stage catalog, keeping only the fields that apply to
    the recipe's model family (the catalog's ``showWhen``). Each row carries the stage default the editor shows for a
    setting the recipe leaves unset; a recipe bound to a Model Studio graph trains the graph (ISS-0250)."""
    fields = {f["key"]: f for f in training_fields() if f["key"] not in BINDING_KEYS}
    defaults = {k: f.get("default") for k, f in fields.items()}
    if graph_bound:
        defaults["model_type"] = "graph"
        # The bound graph decides the family, and the data it reads is described by the Featurize step and the dataset,
        # so a graph recipe is not asked for the family, the data type or the task of a language model.
        for key in ("model_type", "modality", "learning_task"):
            fields.pop(key, None)
    placed = {k for _, keys in FORM_SECTIONS for k in keys}
    sections = [*FORM_SECTIONS, ("Other", tuple(k for k in fields if k not in placed))]
    out = []
    for title, keys in sections:
        rows = []
        for key in keys:
            field = fields.get(key)
            if field is None or not _applies(field, settings, defaults):
                continue
            options = field.get("options")
            rows.append(
                {
                    "key": key,
                    "label": str(field.get("label", key)),
                    "control": CONTROLS.get(str(field.get("type")), "text"),
                    "options": [_option(o) for o in options] if options else None,
                    "columns": field.get("columns"),
                    "switch_key": None,
                    "prefix": None,
                    "suffix": None,
                    "width": None,
                    "decimals": None,
                    "default": defaults.get(key),
                }
            )
        if rows:
            out.append({"title": title, "fields": rows, "full_width": False, "chart": None})
    return out
