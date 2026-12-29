"""The Models, Model card and Export screens' data: registry rows joined with runs, reports and model files.

``RegistryStore`` keeps what users decide (names, versions, stages, cards). Everything else is read where the
platform recorded it: the producing step from the run store, metrics and confusion matrix from the newest evaluation
report on the version's model, sizes and input specs from the model folder, deployments from deployment steps.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Protocol

from backend.core.engines.ml.evaluation.metrics import METRIC_LABELS
from backend.core.features.registry.model_files import DEPLOYMENT_STEP, describe_model, model_uri_of
from backend.core.features.registry.store import RegistryConflictError, RegistryError, RegistryStore
from backend.core.pipeline.engine.run_insights import run_environment, training_step
from backend.core.pipeline.engine.run_store import RunStore, artifact_label
from backend.core.platform.environment import describe_environment, short_commit
from backend.core.platform.first_party import FirstPartyPlugin, install_hint, provider

logger = logging.getLogger(__name__)

TASK_LABELS = {
    "image_classification": "Image classification",
    "tabular_classification": "Tabular classification",
    "regression": "Regression",
    "language_model": "Language model",
    "time_series": "Time series",
    "other": "Other",
}
NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
NAME_MAX_CHARS = 64
RUNNING_STEP = ("pending", "running", "retrying")
CARD_SECTION_KEYS = ("summary", "intended_use", "out_of_scope", "limitations", "ethical_considerations", "licence")
EMPTY_SECTIONS: dict[str, Any] = {
    "summary": "",
    "intended_use": "",
    "out_of_scope": [],
    "limitations": "",
    "ethical_considerations": "",
    "licence": "",
}
LINEAGE_KINDS = {"graph": "graph", "model": "model", "checkpoint": "model", "endpoint": "deployment"}
BYTES_PER_KB = 1_000
BYTES_PER_MB = 1_000_000
PARAMS_PER_MILLION = 1_000_000
PARAMS_PER_THOUSAND = 1_000


def size_label(size_bytes: int) -> str:
    """A file size in the unit that keeps a digit: '84.3 KB', '12.4 MB' (a small model is not '0.1 MB')."""
    if size_bytes < BYTES_PER_MB:
        return f"{size_bytes / BYTES_PER_KB:.1f} KB"
    return f"{size_bytes / BYTES_PER_MB:.1f} MB"


def params_label(parameters: int) -> str:
    """A parameter count with k or M units: '19.6 k params', '11.2 M params' (a small model is not '0.0 M')."""
    if parameters < PARAMS_PER_MILLION:
        if parameters < PARAMS_PER_THOUSAND:
            return f"{parameters} params"
        return f"{parameters / PARAMS_PER_THOUSAND:.1f} k params"
    return f"{parameters / PARAMS_PER_MILLION:.1f} M params"


# Export formats, in display order. Each implemented one is done by the optimization stage (an optimization job);
# the others are listed so the roadmap is visible and cannot be started (as PLANNED_TARGETS for deployments).
EXPORT_FORMATS = (
    ("onnx", "ONNX", ".onnx"),
    ("int8_state_dict", "int8 state dict", ".int8"),
    ("torchscript", "TorchScript", ".pt"),
    ("torch_export", "torch.export", ".pt2"),
    ("huggingface", "Hugging Face format", ""),
    ("tensorrt", "TensorRT", ".plan"),
    ("coreml", "Core ML", ".mlpackage"),
    ("edge", "Edge targets", ""),
)
# Format -> optimization type of the optimization stage that writes it (core/engines/ml/optimization/optimize.py SUPPORTED).
EXPORT_OPTIMIZATION = {"onnx": "onnx", "int8_state_dict": "quantization"}
EXPORT_MESSAGES = {
    "onnx": "exported with torch.onnx and checked against PyTorch on a batch the export did not see.",
    "int8_state_dict": "dynamic int8 quantization of the Linear layers, saved as a state dict.",
}


def _missing_plugin(fmt: str) -> FirstPartyPlugin | None:
    """The plugin whose optimization writes this format, when it is not there."""
    from backend.core.engines.ml.optimization.methods import OPTIMIZATIONS

    kind = EXPORT_OPTIMIZATION[fmt]
    return None if kind in OPTIMIZATIONS else provider("optimization", kind)


class ModelEvaluations(Protocol):
    """The evaluation reports, as the registry reads them (`evaluation.reports.EvaluationReports` implements this)."""

    async def list_reports(self, project_id: str, model_uri: str | None = None) -> list[dict[str, Any]]: ...

    async def latest_for_model(
        self, project_id: str, model_uri: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None: ...


class RegistryRequestError(RegistryError):
    """A registry request with invalid values, explained (answers 400)."""


def _short(execution_id: str) -> str:
    return execution_id.replace("-", "")[:4]


class ModelRegistry:
    """Builds the registry responses for one project."""

    def __init__(self, run_store: RunStore, store: RegistryStore, reports: ModelEvaluations) -> None:
        self.run_store = run_store
        self.store = store
        self.reports = reports

    # --- models -----------------------------------------------------------------------------------------------------

    async def list_models(self, project_id: str) -> list[dict[str, Any]]:
        out = []
        for model in await self.store.list_models(project_id):
            versions = model["versions"]
            stages = {v["stage"]: v["version"] for v in reversed(versions) if v["stage"]}  # newest wins
            out.append(
                {
                    "name": model["name"],
                    "task": model["task"],
                    "task_label": TASK_LABELS.get(model["task"], model["task"]),
                    "version_count": len(versions),
                    "production_version": stages.get("production"),
                    "staging_version": stages.get("staging"),
                    "latest_version": versions[0]["version"] if versions else 0,
                    "updated_at": model["updated_at"],
                }
            )
        return out

    async def get_model(self, project_id: str, name: str) -> dict[str, Any]:
        model = await self.store.get_model(project_id, name)
        latest_by_uri = await self._latest_reports(project_id)
        versions = [await self._version_summary(project_id, v, latest_by_uri) for v in model["versions"]]
        facts = await asyncio.to_thread(describe_model, model["versions"][0]["model_uri"]) if versions else {}
        graph_id = await self._graph_id(project_id, model["versions"][0]) if versions else None
        used = {key for v in versions for key in (v["metrics"] or {})}
        return {
            "name": model["name"],
            "task": model["task"],
            "task_label": TASK_LABELS.get(model["task"], model["task"]),
            "description": model["description"],
            "classes": facts.get("classes"),
            "graph_id": graph_id,
            "graph_name": facts.get("graph_name") if graph_id else None,
            "metric_labels": {key: METRIC_LABELS.get(key, key) for key in sorted(used)},
            "versions": versions,
            "created_at": model["created_at"],
            "updated_at": model["updated_at"],
        }

    async def create_model(
        self, project_id: str, name: str, task: str, description: str | None, model_uri: str | None, user: str
    ) -> dict[str, Any]:
        if not NAME_PATTERN.match(name) or len(name) > NAME_MAX_CHARS:
            raise RegistryRequestError("A model name is lowercase kebab-case (letters, digits, '-'), 1-64 characters")
        if task not in TASK_LABELS:
            raise RegistryRequestError(f"Unknown task '{task}'; use one of {', '.join(TASK_LABELS)}")
        source = await self._source_step(project_id, model_uri) if model_uri else None
        await self.store.create_model(project_id, name, task, description, user)
        if model_uri and source is not None:
            await self._add(project_id, name, model_uri, None, None, user, source)
        return await self.get_model(project_id, name)

    # --- versions ---------------------------------------------------------------------------------------------------

    async def _source_step(self, project_id: str, model_uri: str) -> dict[str, Any]:
        """The step whose model output ``model_uri`` is; refuses anything else (another project's, a dataset, ...)."""
        for step in await self.run_store.artifact_steps(model_uri, project_id):
            # With ARTIFACT_STORE=s3 a step has the local folder (outputs) and its object-store copy (artifacts):
            # the model is either of them (merging the two dicts would hide the local path).
            written = {(step.get("outputs") or {}).get("model_path"), (step.get("artifacts") or {}).get("model_path")}
            if model_uri in written:
                return step
        raise RegistryRequestError(f"{model_uri} is not a model written by a run of this project")

    async def _add(
        self,
        project_id: str,
        name: str,
        model_uri: str,
        stage: str | None,
        description: str | None,
        user: str,
        source: dict[str, Any],
    ) -> dict[str, Any]:
        return await self.store.add_version(
            project_id,
            name,
            model_uri,
            stage=stage,
            description=description,
            execution_id=source.get("execution_id"),
            node_id=source.get("node_id"),
            created_by=user,
        )

    async def add_version(
        self, project_id: str, name: str, model_uri: str, stage: str | None, description: str | None, user: str
    ) -> dict[str, Any]:
        await self.store.get_model(project_id, name)  # 404 before 400 for an unknown model
        source = await self._source_step(project_id, model_uri)
        row = await self._add(project_id, name, model_uri, stage, description, user, source)
        return await self._version_summary(project_id, row, await self._latest_reports(project_id))

    async def add_promoted_version(
        self,
        project_id: str,
        name: str,
        model_uri: str,
        source: dict[str, Any],
        description: str | None,
        user: str,
    ) -> dict[str, Any]:
        """A new version from a promoted checkpoint (a copy of its weights at ``model_uri``); ``source`` names the
        run and step that saved the checkpoint (``execution_id``, ``node_id``)."""
        await self.store.get_model(project_id, name)
        row = await self._add(project_id, name, model_uri, None, description, user, source)
        return await self._version_summary(project_id, row, await self._latest_reports(project_id))

    async def update_version(
        self, project_id: str, name: str, version: int, stage: str | None, description: str | None
    ) -> dict[str, Any]:
        row = await self.store.get_version(project_id, name, version)
        current = await self._version_summary(project_id, row, {})
        if stage is not None and current["stage"] == "training":
            raise RegistryRequestError(f"v{version} is still being trained; promote it when its run has finished")
        row = await self.store.update_version(project_id, name, version, stage=stage, description=description)
        return await self._version_summary(project_id, row, await self._latest_reports(project_id))

    async def _refuse_if_deployed(self, project_id: str, name: str, row: dict[str, Any]) -> None:
        if await self._deployments(project_id, row["model_uri"]):
            raise RegistryConflictError(
                f"{name} v{row['version']} is deployed; remove its deployment before deleting it from the registry"
            )

    async def delete_version(self, project_id: str, name: str, version: int) -> dict[str, Any]:
        """Delete a version from the registry (its files stay with the run that made them); a deployed version is
        refused (``RegistryConflictError``)."""
        row = await self.store.get_version(project_id, name, version)
        await self._refuse_if_deployed(project_id, name, row)
        return await self.store.delete_version(project_id, name, version)

    async def delete_model(self, project_id: str, name: str) -> dict[str, Any]:
        """Delete a model and its versions from the registry; refused while any version is deployed."""
        model = await self.store.get_model(project_id, name)
        for row in model["versions"]:
            await self._refuse_if_deployed(project_id, name, row)
        return await self.store.delete_model(project_id, name)

    async def _latest_reports(self, project_id: str) -> dict[str, dict[str, Any]]:
        """Newest evaluation report summary per evaluated model path."""
        latest: dict[str, dict[str, Any]] = {}
        for report in await self.reports.list_reports(project_id):  # newest first
            latest.setdefault(report["model_uri"], report)
        return latest

    async def _source(self, project_id: str, row: dict[str, Any]) -> dict[str, Any] | None:
        for step in await self.run_store.artifact_steps(row["model_uri"], project_id):
            if row["execution_id"] in (None, step["execution_id"]):
                return step
        return None

    async def _version_summary(
        self, project_id: str, row: dict[str, Any], latest_by_uri: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        step = await self._source(project_id, row)
        facts = await asyncio.to_thread(describe_model, row["model_uri"])
        report = latest_by_uri.get(row["model_uri"])
        running = step is not None and step.get("status") in RUNNING_STEP
        return {
            "model_id": None,
            "name": row["model_name"],
            "version": row["version"],
            "description": row["description"],
            "size_bytes": facts.get("size_bytes"),
            "model_name": row["model_name"],
            "uri": row["model_uri"],
            "created_at": row["created_at"],
            "source_execution_id": row["execution_id"],
            "stage": "training" if running else row["stage"],
            "source": {
                "execution_id": step["execution_id"],
                "run_number": step.get("run_number"),
                "node_id": step["node_id"],
                "step_name": step.get("name") or step["node_id"],
            }
            if step
            else None,
            "model_uri": row["model_uri"],
            "metrics": report["headline"] if report else None,
            "metrics_provisional": False if report else None,
            "optimization": facts.get("optimization"),
        }

    async def _graph_id(self, project_id: str, row: dict[str, Any]) -> str | None:
        """The Model Studio graph a model was trained from, when its training step names one."""
        lineage = await self.run_store.lineage(row["model_uri"], project_id, "up")
        graphs = [n["uri"] for n in lineage["nodes"] if n["kind"] == "graph"]
        return graphs[0].removeprefix("graph:") if graphs else None

    async def _deployments(self, project_id: str, model_uri: str) -> list[dict[str, Any]]:
        steps = await self.run_store.steps([DEPLOYMENT_STEP], project_id, include_removed=False)
        return [s for s in steps if s.get("status") == "completed" and s.get("job_id") and model_uri_of(s) == model_uri]

    async def _lineage(
        self, project_id: str, row: dict[str, Any], deployments: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Chips from the first input to this version and its deployments, following one input per step."""
        graph = await self.run_store.lineage(row["model_uri"], project_id, "up")
        kinds = {n["uri"]: n["kind"] for n in graph["nodes"]}
        chips: list[dict[str, Any]] = []
        current, seen = row["model_uri"], {row["model_uri"]}
        while True:
            edge = next((e for e in graph["edges"] if e["dst"] == current and e["src"] not in seen), None)
            if edge is None:
                break
            run = f" · run #{edge['run_number']}" if edge.get("run_number") else ""
            chips.append({"label": f"{edge['step_name']}{run}", "kind": "step", "uri": None, "current": False})
            kind = LINEAGE_KINDS.get(kinds.get(edge["src"], ""), "data")
            chips.append({"label": artifact_label(edge["src"]), "kind": kind, "uri": edge["src"], "current": False})
            current = edge["src"]
            seen.add(current)
        chips.reverse()
        chips.append(
            {
                "label": f"{row['model_name']} v{row['version']}",
                "kind": "model",
                "uri": row["model_uri"],
                "current": True,
            }
        )
        chips.extend(
            {"label": f"deployment dep-{_short(str(d['job_id']))}", "kind": "deployment", "uri": None, "current": False}
            for d in deployments
        )
        return chips

    async def version_detail(self, project_id: str, name: str, version: int) -> dict[str, Any]:
        row = await self.store.get_version(project_id, name, version)
        latest = await self.reports.latest_for_model(project_id, row["model_uri"])
        summary = await self._version_summary(project_id, row, {row["model_uri"]: latest[0]} if latest else {})
        facts = await asyncio.to_thread(describe_model, row["model_uri"])
        deployments = await self._deployments(project_id, row["model_uri"])
        matrix = (latest[1].get("confusion_matrix") if latest else None) or None
        return {
            "summary": summary,
            "evaluation_report_id": latest[0]["report_id"] if latest else None,
            "evaluation_split": latest[0]["split"] if latest else None,
            "evaluation_samples": latest[0]["samples"] if latest else None,
            "evaluation_unit": latest[0]["sample_unit"] if latest else None,
            "confusion_matrix": {"labels": matrix["labels"], "matrix": matrix["matrix"]} if matrix else None,
            "reproducibility": await self._reproducibility(project_id, row, facts),
            "deployments": [str(d["job_id"]) for d in deployments],
            "lineage": await self._lineage(project_id, row, deployments),
        }

    async def _reproducibility(self, project_id: str, row: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
        """``ReproducibilityRecord`` from the producing run (ISS-0111): its environment and the content hash of the
        training data its training step read (else of the data the producing step read). Runs from before the run
        environment was recorded fall back to what the model folder says (torch version, device)."""
        step = await self._source(project_id, row)
        run = await self.run_store.get(str(step["execution_id"])) if step else None
        environment = run_environment(run) if run else None
        data_hash = None
        for candidate in [training_step(run) if run else None, step]:
            hashes = (candidate or {}).get("input_hashes") or {}
            data = [h for h in hashes.values() if isinstance(h, dict) and h.get("kind") == "data"]
            digest = data[0].get("sha256") if data else None
            if digest:
                data_hash = f"sha256:{digest}"
                break
        if environment is not None:
            code_version = short_commit(environment.code_version, environment.code_version_source)
            described: str | None = describe_environment(environment)
        else:
            code_version = None
            parts = (f"torch {facts['torch_version']}" if facts.get("torch_version") else "", facts.get("device") or "")
            described = " · ".join(p for p in parts if p) or None
        return {
            "code_version": code_version,
            "environment": described,
            "data_hash": data_hash,
            "seed": facts.get("seed"),
        }

    # --- model card -------------------------------------------------------------------------------------------------

    async def card(self, project_id: str, name: str, version: int) -> dict[str, Any]:
        model = await self.store.get_model(project_id, name)
        row = await self.store.get_version(project_id, name, version)
        latest = await self.reports.latest_for_model(project_id, row["model_uri"])
        summary = await self._version_summary(project_id, row, {row["model_uri"]: latest[0]} if latest else {})
        facts = await asyncio.to_thread(describe_model, row["model_uri"])
        deployments = await self._deployments(project_id, row["model_uri"])
        stored = row["card"] or {}
        sections = {**EMPTY_SECTIONS, **(stored.get("sections") or {})}
        slices = []
        metric_labels: dict[str, str] = {}
        if latest:
            report = latest[0]
            slices.append(
                {
                    "name": f"All {report['split']} {report['sample_unit'] or 'samples'}",
                    "samples": report["samples"],
                    "metrics": report["headline"],
                    "delta_vs_overall": {k: 0.0 for k in report["headline"]},
                    "status": None,
                }
            )
            metric_labels = {k: METRIC_LABELS.get(k, k) for k in report["headline"]}
        return {
            "model_name": name,
            "version": version,
            "stage": summary["stage"],
            "owner": model["created_by"],
            "updated_by": row["card_updated_by"],
            "updated_at": row["card_updated_at"],
            "sections": sections,
            "training_data": self._training_data(facts, stored.get("training_data_notes")),
            "metric_labels": metric_labels,
            "slices": slices,
            "facts": self._facts(model, row, summary, facts, deployments, sections),
            "usage": await self._usage(row["model_uri"], deployments),
            "evaluation_report_id": latest[0]["report_id"] if latest else None,
            "model_uri": row["model_uri"],
        }

    @staticmethod
    def _training_data(facts: dict[str, Any], notes: str | None) -> dict[str, Any] | None:
        dataset = facts.get("dataset_path")
        if not dataset or facts.get("dataset_rows") is None:
            return None
        held_out = float(facts.get("validation_split") or 0)
        split = (
            f"{round(100 * (1 - held_out))} / {round(100 * held_out)} train / validation, random (seed {facts.get('data_seed')})"
            if held_out
            else "all rows used for training"
        )
        return {
            "dataset_uri": dataset,
            "dataset_name": artifact_label(dataset),
            "samples": int(facts["dataset_rows"]),
            "sample_unit": "images" if facts.get("input_kind") == "image_folder" else "rows",
            "sample_note": None,
            "split": split,
            "notes": notes,
        }

    @staticmethod
    def _facts(
        model: dict[str, Any],
        row: dict[str, Any],
        summary: dict[str, Any],
        facts: dict[str, Any],
        deployments: list[dict[str, Any]],
        sections: dict[str, Any],
    ) -> list[dict[str, str]]:
        out = [{"key": "version", "label": "Version", "value": f"v{row['version']} · {row['created_at']:%d %b %Y}"}]
        if model["created_by"]:
            out.append({"key": "owner", "label": "Owner", "value": str(model["created_by"])})
        if sections.get("licence"):
            out.append({"key": "licence", "label": "Licence", "value": str(sections["licence"])})
        if facts.get("architecture"):
            out.append({"key": "architecture", "label": "Architecture", "value": str(facts["architecture"])})
        size = []
        if facts.get("size_bytes") is not None:
            size.append(
                size_label(int(facts["size_bytes"]))
                + (f" {facts['optimization']}" if facts.get("optimization") else "")
            )
        if facts.get("parameters"):
            size.append(params_label(int(facts["parameters"])))
        if size:
            out.append({"key": "size", "label": "Size", "value": " · ".join(size)})
        source = summary.get("source")
        if source and source.get("run_number"):
            device = f" · {facts['device']}" if facts.get("device") else ""
            out.append({"key": "trained_on", "label": "Trained on", "value": f"run #{source['run_number']}{device}"})
        if facts.get("input_spec"):
            out.append({"key": "input", "label": "Input", "value": str(facts["input_spec"])})
        classes = facts.get("classes")
        if facts.get("task") == "classification" and classes:
            out.append({"key": "output", "label": "Output", "value": f"{len(classes)} classes + probabilities"})
        elif facts.get("task") == "regression":
            out.append({"key": "output", "label": "Output", "value": "a number"})
        elif facts.get("kind") == "language_model":
            out.append({"key": "output", "label": "Output", "value": "generated text"})
        if deployments:
            labels = ", ".join(f"dep-{_short(str(d['job_id']))}" for d in deployments)
            out.append({"key": "serving", "label": "Serving", "value": f"{labels} · Docker"})
        return out

    @staticmethod
    async def _usage(model_uri: str, deployments: list[dict[str, Any]]) -> dict[str, str]:
        """How to call the model: the HTTP snippet of its newest deployment (there is no SDK yet)."""
        from backend.core.engines.ml.serving.deploy import usage

        for step in deployments:
            endpoint = (step.get("outputs") or {}).get("endpoint")
            if endpoint:
                with_key = bool((step.get("settings") or {}).get("require_api_key"))
                snippets = await asyncio.to_thread(usage, str(endpoint), model_uri, with_key)
                return {"curl": snippets.get("predict") or snippets.get("generate") or snippets["health"]}
        return {}

    async def set_card(
        self, project_id: str, name: str, version: int, sections: dict[str, Any], notes: str | None, user: str
    ) -> dict[str, Any]:
        unknown = set(sections) - set(CARD_SECTION_KEYS)
        if unknown:
            raise RegistryRequestError(f"Unknown card sections: {', '.join(sorted(unknown))}")
        await self.store.set_card(project_id, name, version, {"sections": sections, "training_data_notes": notes}, user)
        return await self.card(project_id, name, version)

    # --- export -----------------------------------------------------------------------------------------------------

    async def export_formats(self, project_id: str, name: str, version: int) -> dict[str, Any]:
        row = await self.store.get_version(project_id, name, version)
        facts = await asyncio.to_thread(describe_model, row["model_uri"])
        if not facts.get("kind"):
            raise RegistryRequestError(f"{row['model_uri']} is not a model folder on this server")
        formats = [self._format(fid, label, ext, name, version, facts) for fid, label, ext in EXPORT_FORMATS]
        supported = [f["id"] for f in formats if f["status"] == "supported"]
        return {
            "model_kind": facts["kind"],
            "parameters": facts.get("parameters"),
            "input_spec": facts.get("input_spec"),
            "formats": formats,
            "default_format": supported[0] if supported else formats[0]["id"],
        }

    @staticmethod
    def _format(fid: str, label: str, ext: str, name: str, version: int, facts: dict[str, Any]) -> dict[str, Any]:
        graph = facts["kind"] == "graph"
        status, reason = "coming_soon", None
        if fid == "onnx":
            status, reason = (
                ("supported", None) if graph else ("not_applicable", "ONNX export is for Model Studio graph models")
            )
        elif fid == "int8_state_dict":
            status = "supported"
        elif fid == "huggingface":
            status, reason = (
                ("not_applicable", "Not applicable to graph models")
                if graph
                else ("not_applicable", "Already stored in Hugging Face format: use Download on the Models screen")
            )
        if status == "supported" and facts.get("optimization"):
            status, reason = (
                "unsupported",
                f"This version is already optimized ({facts['optimization']}); export the unoptimized one",
            )
        plugin = _missing_plugin(fid) if status == "supported" else None
        if plugin is not None:
            status, reason = "unsupported", f"To export to {label}, {install_hint(plugin)}"
        check: dict[str, Any] | None = None
        if status == "supported":
            check = {
                "supported": True,
                "message": EXPORT_MESSAGES[fid],
                "estimated_size_bytes": facts.get("size_bytes"),
                "unsupported_components": [],
            }
        return {
            "id": fid,
            "label": label,
            "status": status,
            "reason": reason,
            "plugin": plugin.name if plugin else None,
            "fields": [],  # the exporters take no options yet; their settings are fixed (see EXPORT_MESSAGES)
            "check": check,
            "default_artifact_name": f"{name}-v{version}{ext}" if status == "supported" else None,
        }

    async def export_job(
        self, project_id: str, name: str, version: int, fmt: str, options: dict[str, Any]
    ) -> tuple[str, str]:
        """(optimization type, model path) for an export request; refuses formats this version cannot export."""
        catalog = await self.export_formats(project_id, name, version)
        found = next((f for f in catalog["formats"] if f["id"] == fmt), None)
        if found is None or found["status"] != "supported":
            reason = found and found["reason"]
            raise RegistryRequestError(
                f"Export to '{fmt}' is not available for this version" + (f": {reason}" if reason else "")
            )
        if options:
            raise RegistryRequestError(f"'{fmt}' export takes no options; got {', '.join(sorted(options))}")
        row = await self.store.get_version(project_id, name, version)
        return EXPORT_OPTIMIZATION[fmt], row["model_uri"]
