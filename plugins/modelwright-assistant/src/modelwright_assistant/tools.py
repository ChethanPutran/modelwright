"""The assistant's tools: read-only views of the caller's project (stage catalog, runs, datasets, the canvas, a model
graph) and two that only shape the reply (a draft proposal, follow-up chips). No tool writes, runs or deploys
anything; proposals are data the user applies on the canvas after accepting them.

``TOOLS`` are the definitions sent to the model; ``Toolbox`` runs a call for one message and collects what the reply
carries (proposals, the evidence it is based on, suggestions).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from backend.core.features.assistant.platform import Platform
from backend.core.features.assistant.store import PROPOSAL_PREFIX, new_id
from backend.core.features.workspace.tour import STEPS as TOUR_STEPS
from backend.core.pipeline.engine.stage_catalog import stage_catalog

logger = logging.getLogger(__name__)

MAX_RUNS = 20
DEFAULT_RUNS = 10
MAX_DATASETS = 50
MAX_SUGGESTIONS = 4
MAX_PROPOSALS = 3
MAX_RESULT_CHARS = 20_000
MAX_EVIDENCE_FILES = 200
MAX_GRAPH_NODES = 200


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "step id; an existing canvas step's id for update or remove"},
        "name": {"type": "string"},
        "type": {"type": "string", "description": "stage id from list_stages"},
        "summary": {"type": "string", "description": "one line shown under the name on the canvas"},
        "role": {"type": "string", "enum": ["source", "transform", "split", "output"]},
        "config": {"type": "object", "description": "stage config: field keys from describe_stage"},
        "depends_on": {"type": "array", "items": {"type": "string"}},
        "action": {"type": "string", "enum": ["add", "update", "remove"]},
    },
    "required": ["id", "name", "type", "config", "depends_on", "action"],
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "describe_screen",
        "description": "How to use one screen of the app, step by step, with the names of its buttons. Call it before "
        "telling the user how to do something.",
        "input_schema": _schema(
            {"screen": {"type": "string", "description": "a name from the list of screens"}}, ["screen"]
        ),
    },
    {
        "name": "list_stages",
        "description": "The pipeline stages this platform offers (id, name, what each needs and produces). Only "
        "these stages can be proposed.",
        "input_schema": _schema({}),
    },
    {
        "name": "describe_stage",
        "description": "One stage's config fields: keys, types, defaults, allowed options and limits. Call it "
        "before proposing a config for that stage.",
        "input_schema": _schema({"stage_id": {"type": "string"}}, ["stage_id"]),
    },
    {
        "name": "list_runs",
        "description": "Recent pipeline runs of this project, newest first, with each step's status.",
        "input_schema": _schema({"limit": {"type": "integer", "minimum": 1, "maximum": MAX_RUNS}}),
    },
    {
        "name": "explain_run",
        "description": "One run of this project in detail: every step's status, message, error and settings. Use "
        "it to explain why a run or step failed.",
        "input_schema": _schema({"execution_id": {"type": "string"}}, ["execution_id"]),
    },
    {
        "name": "list_datasets",
        "description": "Datasets uploaded to this project (id, name, version, kind, size).",
        "input_schema": _schema({}),
    },
    {
        "name": "describe_dataset",
        "description": "One dataset of this project: metadata, item count and the problems its quality checks found.",
        "input_schema": _schema({"dataset_id": {"type": "string"}}, ["dataset_id"]),
    },
    {
        "name": "validate_canvas",
        "description": "Validate the pipeline currently on the user's canvas (the same check as the Validate button).",
        "input_schema": _schema({}),
    },
    {
        "name": "describe_model_graph",
        "description": "The Model Studio graph this conversation is about: its nodes (component and params) and edges.",
        "input_schema": _schema({}),
    },
    {
        "name": "propose_steps",
        "description": "Attach a draft to your reply: a new pipeline (draft_pipeline), steps to add (add_steps), "
        "changed steps (update_steps) or a fix for a problem (fix). Nothing changes until the user accepts it on "
        "the canvas. The result lists problems found when checking the steps against the stage catalog; fix them "
        "with another call if needed.",
        "input_schema": _schema(
            {
                "kind": {"type": "string", "enum": ["draft_pipeline", "add_steps", "update_steps", "fix"]},
                "title": {"type": "string"},
                "steps": {"type": "array", "items": _STEP_SCHEMA, "minItems": 1},
                "rationale": {"type": "string", "description": "why these stages and settings, in one or two lines"},
            },
            ["kind", "title", "steps"],
        ),
    },
    {
        "name": "suggest_followups",
        "description": f"Up to {MAX_SUGGESTIONS} short follow-up questions or requests the user can click.",
        "input_schema": _schema(
            {"suggestions": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_SUGGESTIONS}},
            ["suggestions"],
        ),
    },
]


class ToolInputError(ValueError):
    """The model called a tool with input that does not fit its schema."""


class _ScreenInput(BaseModel):
    screen: str


class _StageId(BaseModel):
    stage_id: str


class _RunsInput(BaseModel):
    limit: int = Field(DEFAULT_RUNS, ge=1, le=MAX_RUNS)


class _RunInput(BaseModel):
    execution_id: str


class _DatasetInput(BaseModel):
    dataset_id: str


class _Step(BaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    type: str
    summary: str | None = None
    role: Literal["source", "transform", "split", "output"] = "transform"
    config: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    action: Literal["add", "update", "remove"] = "add"


class _ProposalInput(BaseModel):
    kind: Literal["draft_pipeline", "add_steps", "update_steps", "fix"]
    title: str = Field(min_length=1)
    steps: list[_Step] = Field(min_length=1)
    rationale: str | None = None


class _SuggestionsInput(BaseModel):
    suggestions: list[str]


def _value(status: Any) -> Any:
    return getattr(status, "value", status)


def _screens() -> list[dict[str, Any]]:
    """The screens as the product tour explains them, each with the sidebar section it is in."""
    return [
        {**feature, "section": step["title"]} for step in TOUR_STEPS for feature in (step.get("features") or [step])
    ]


def screen_list() -> str:
    """One line per screen for the system prompt: a model that only had a tool for it guessed the screen instead."""
    return "\n".join(f"- {s['title']} ({s['section']}): {s['text']}" for s in _screens())


def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "execution_id": str(run.get("execution_id")),
        "run_number": run.get("run_number"),
        "pipeline_name": run.get("pipeline_name"),
        "status": _value(run.get("status")),
        "started_at": run.get("started_at"),
        "ended_at": run.get("ended_at"),
        "error": run.get("error"),
        "steps": [
            {"name": s.get("name"), "type": s.get("type"), "status": _value(s.get("status"))}
            for s in run.get("steps") or []
        ],
    }


def _run_detail(run: dict[str, Any]) -> dict[str, Any]:
    detail = _run_summary(run)
    detail["steps"] = [
        {
            "node_id": s.get("node_id"),
            "name": s.get("name"),
            "type": s.get("type"),
            "status": _value(s.get("status")),
            "message": s.get("message"),
            "error": s.get("error"),
            "depends_on": s.get("depends_on"),
            "settings": s.get("settings"),
        }
        for s in run.get("steps") or []
    ]
    return detail


def _field_view(field: dict[str, Any]) -> dict[str, Any]:
    keys: tuple[str, ...] = ("key", "label", "type", "default", "min", "max", "helperText")
    view: dict[str, Any] = {k: field[k] for k in keys if k in field}
    if field.get("options"):
        view["options"] = [o["value"] for o in field["options"] if not o.get("disabled")]
    return view


def _dataset_view(meta: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "name", "version", "kind", "modality", "format", "size_bytes", "files", "created_at")
    return {k: meta[k] for k in keys if k in meta and not isinstance(meta[k], list | dict)}


def _dump(value: Any) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + " …(truncated)"


class Toolbox:
    """Runs the model's tool calls for one message, in one project, and collects what the reply carries."""

    def __init__(self, platform: Platform, project_id: str, context: dict[str, Any]) -> None:
        self.platform = platform
        self.project_id = project_id
        self.context = context
        self.proposals: list[dict[str, Any]] = []
        self.based_on: list[dict[str, Any]] = []
        self.suggestions: list[str] = []
        self._catalog = {s["id"]: s for s in stage_catalog()}

    def _evidence(self, kind: str, label: str, dataset_id: str | None = None, files: list[str] | None = None) -> None:
        if any(e["label"] == label for e in self.based_on):
            return
        self.based_on.append({"kind": kind, "label": label, "dataset_id": dataset_id, "files": files})

    async def run(self, name: str, raw: Any) -> tuple[str, bool]:
        """The result text of a tool call and whether it is an error (sent back to the model as such)."""
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return f"Unknown tool {name!r}", True
        try:
            result = await handler(raw if isinstance(raw, dict) else {})
        except (ValidationError, ToolInputError) as exc:
            return f"Invalid input for {name}: {exc}", True
        except LookupError as exc:
            return str(exc), True
        return _dump(result), False

    async def _tool_describe_screen(self, raw: dict[str, Any]) -> Any:
        wanted = _ScreenInput.model_validate(raw).screen
        screens = _screens()
        found = next((s for s in screens if s["title"].lower() == wanted.lower()), None)
        if found is None:
            raise LookupError(f"No screen {wanted!r}; the screens are: {', '.join(s['title'] for s in screens)}")
        how = [step["text"] for step in found.get("how") or []]
        return {"name": found["title"], "section": found["section"], "for": found["text"], "how": how}

    async def _tool_list_stages(self, _: dict[str, Any]) -> Any:
        return [
            {"id": s["id"], "name": s["name"], "requires": s.get("requires"), "produces": s.get("produces")}
            for s in self._catalog.values()
        ]

    async def _tool_describe_stage(self, raw: dict[str, Any]) -> Any:
        stage_id = _StageId.model_validate(raw).stage_id
        stage = self._catalog.get(stage_id)
        if stage is None:
            raise LookupError(f"No stage {stage_id!r}; list_stages gives the ids")
        self._evidence("stage_catalog", f"Stage catalog: {stage['name']}")
        return {
            "id": stage["id"],
            "name": stage["name"],
            "fields": [_field_view(f) for f in stage.get("fields", [])],
            "advanced_fields": [_field_view(f) for f in stage.get("advancedFields", [])],
        }

    async def _tool_list_runs(self, raw: dict[str, Any]) -> Any:
        limit = _RunsInput.model_validate(raw).limit
        return [_run_summary(r) for r in await self.platform.runs(self.project_id, limit)]

    async def _tool_explain_run(self, raw: dict[str, Any]) -> Any:
        execution_id = _RunInput.model_validate(raw).execution_id
        runs = await self.platform.runs(self.project_id, MAX_RUNS * 5)
        found = next((r for r in runs if str(r.get("execution_id")) == execution_id), None)
        if found is None:
            raise LookupError(f"No run {execution_id!r} in this project")
        return _run_detail(found)

    async def _tool_list_datasets(self, _: dict[str, Any]) -> Any:
        return [_dataset_view(m) for m in (await self.platform.datasets(self.project_id))[:MAX_DATASETS]]

    async def _tool_describe_dataset(self, raw: dict[str, Any]) -> Any:
        dataset_id = _DatasetInput.model_validate(raw).dataset_id
        facts = await self.platform.dataset_facts(self.project_id, dataset_id)
        if facts is None:
            raise LookupError(f"No dataset {dataset_id!r} in this project")
        meta = facts.get("meta") or {}
        name = meta.get("name") or dataset_id
        count = facts.get("item_count")
        problems = facts.get("quality_problems") or []
        label = f"{name}: {count} items" if count is not None else str(name)
        if problems:
            label += f", {len(problems)} quality problem{'s' if len(problems) > 1 else ''}"
        self._evidence("dataset", label, dataset_id=dataset_id)
        return {"dataset": _dataset_view(meta), "item_count": count, "quality_problems": problems}

    def _canvas(self) -> dict[str, Any]:
        pipeline = self.context.get("pipeline") or {}
        return {
            "name": pipeline.get("name") or "Pipeline Canvas",
            "nodes": pipeline.get("nodes") or [],
            "edges": pipeline.get("edges") or [],
        }

    async def _tool_validate_canvas(self, _: dict[str, Any]) -> Any:
        canvas = self._canvas()
        if not canvas["nodes"]:
            return {"valid": False, "errors": ["The canvas has no steps yet"]}
        errors = await self.platform.validate(self.project_id, canvas)
        self._evidence("validation", "Canvas valid" if not errors else f"Validation: {errors[0]}")
        return {"valid": not errors, "errors": errors}

    async def _tool_describe_model_graph(self, _: dict[str, Any]) -> Any:
        graph_id = self.context.get("graph_id")
        if not graph_id:
            raise LookupError("This conversation is not about a model graph")
        graph = await self.platform.graph(self.project_id, graph_id)
        if graph is None:
            raise LookupError(f"No model graph {graph_id!r} in this project")
        nodes = graph.get("nodes") or []
        return {**graph, "nodes": nodes[:MAX_GRAPH_NODES], "truncated": len(nodes) > MAX_GRAPH_NODES}

    async def _tool_propose_steps(self, raw: dict[str, Any]) -> Any:
        if len(self.proposals) >= MAX_PROPOSALS:
            raise ToolInputError(f"At most {MAX_PROPOSALS} proposals per reply")
        body = _ProposalInput.model_validate(raw)
        unknown = sorted({s.type for s in body.steps if s.action != "remove"} - set(self._catalog))
        if unknown:  # nothing the user could accept: the model corrects it instead
            raise ToolInputError(
                f"no such stages: {', '.join(unknown)}. Nothing was attached. Propose again with these stage ids only: "
                f"{', '.join(self._catalog)}"
            )
        steps, problems = self._check_steps(body.steps)
        proposal = {
            "id": new_id(PROPOSAL_PREFIX),
            "kind": body.kind,
            "title": body.title,
            "status": "pending",
            "steps": steps,
            "applied_step_ids": [],
            "problems": problems,
            "rationale": body.rationale,
        }
        self.proposals.append(proposal)
        return {"proposal_id": proposal["id"], "problems": problems, "steps": len(steps)}

    async def _tool_suggest_followups(self, raw: dict[str, Any]) -> Any:
        items = [s.strip() for s in _SuggestionsInput.model_validate(raw).suggestions if s.strip()]
        self.suggestions = items[:MAX_SUGGESTIONS]
        return {"suggestions": self.suggestions}

    def _check_steps(self, steps: list[_Step]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Check each step against the stage catalog (served from the stage config models): unknown stages and
        out-of-range or unknown option values are errors; unknown config keys are dropped with a warning."""
        problems: list[dict[str, Any]] = []
        known_ids = {s.id for s in steps} | {str(n.get("id")) for n in self._canvas()["nodes"]}
        out = []
        for step in steps:

            def problem(message: str, severity: str = "error", step_id: str = step.id) -> None:
                problems.append({"step_id": step_id, "message": message, "severity": severity})

            config = dict(step.config)
            stage = self._catalog.get(step.type)
            if stage is None:
                problem(f"{step.type!r} is not a stage of this platform")
            else:
                fields = {f["key"]: f for f in [*stage.get("fields", []), *stage.get("advancedFields", [])]}
                for key in list(config):
                    field = fields.get(key)
                    if field is None:
                        problem(f"{stage['name']} has no setting {key!r}; it was left out", "warning")
                        config.pop(key)
                        continue
                    self._check_value(field, config[key], problem)
            for dep in step.depends_on:
                if dep not in known_ids:
                    problem(f"depends on {dep!r}, which is neither in this draft nor on the canvas", "warning")
            out.append({**step.model_dump(), "config": config})
        return out, problems

    @staticmethod
    def _check_value(field: dict[str, Any], value: Any, problem: Any) -> None:
        label = field.get("label") or field["key"]
        options = [o["value"] for o in field.get("options") or [] if not o.get("disabled")]
        kind = field.get("type")
        allowed = {str(o) for o in options}  # select values are strings; a number config matches its text
        if options and kind == "select" and str(value) not in allowed:
            problem(f"{label}: {value!r} is not one of {options}")
        if options and kind == "multiselect" and isinstance(value, list):
            for item in value:
                if str(item) not in allowed:
                    problem(f"{label}: {item!r} is not one of {options}")
        if isinstance(value, int | float) and not isinstance(value, bool):
            low, high = field.get("min"), field.get("max")
            if (low is not None and value < low) or (high is not None and value > high):
                problem(f"{label}: {value} is outside {low}..{high}")
