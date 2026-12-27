"""Pipeline templates: ready-made stage sequences for the Templates gallery (d21 "Templates", ISS-0059).

A template is an ordered list of stages from the stage catalog with starting settings. A run chains the stages in
order, and empty inputs are wired from the nearest upstream step that produces them (artifact_resolver), so a
template needs no explicit artifact references. Inputs the user must give (a topic, an uploaded dataset, a Model
Studio graph) are listed in ``inputs``. ``check_templates`` validates every template against the catalog; a test runs
it, so a renamed stage or field fails CI instead of breaking the gallery.

Instantiating a template returns builder stages ({id, type, name, config}) that the pipeline canvas loads. Saving the
result as a pipeline definition waits for the definitions store (d21 "Workspace").
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.core.engines.ml.modalities.icons import modality_icon
from backend.core.pipeline.engine.stage_catalog import stage_catalog

MODALITY_LABELS: dict[str, str] = {
    "image": "Vision",
    "tabular": "Tabular",
    "text": "Text",
    "audio": "Audio",
    "time_series": "Time series",
}


class TemplateStepDef(BaseModel):
    key: str = Field(description="Step id within the template")
    stage: str = Field(description="Stage id from GET /pipelines/stages")
    config: dict[str, Any] = Field(default_factory=dict, description="Starting settings; the catalog fills the rest")
    label: str | None = Field(default=None, description="What the step does in this template; default the stage name")
    kind: str | None = Field(default=None, description="Short role shown next to the step (train, eval, deploy, ...)")


class TemplateInputDef(BaseModel):
    step: str = Field(description="Key of the step the input belongs to")
    field: str = Field(description="Field key in that stage's settings")
    help: str = Field(description="What to give, in a sentence")


class TemplateDef(BaseModel):
    id: str
    name: str
    description: str
    modality: str
    tags: list[str] = Field(default_factory=list)
    steps: list[TemplateStepDef]
    inputs: list[TemplateInputDef] = Field(default_factory=list)
    disabled_reason: str | None = None
    summary: str = Field(default="", description="One line for the gallery card; default the description")
    chips: list[str] = Field(default_factory=list, description="Short words on the card header, in pipeline order")
    source: str | None = Field(default=None, description="The data the pipeline starts from, shown before the steps")
    provide: str | None = Field(default=None, description="What the user gives, in a sentence")
    estimate: str | None = Field(default=None, description="Rough time and memory of a run")


TEMPLATES: list[TemplateDef] = [
    TemplateDef(
        id="image_classifier",
        name="Image classifier",
        summary="Fine-tune ResNet or ViT on labelled images.",
        description=(
            "Fine-tune a pretrained CNN on a folder of labelled images, evaluate it on a held-out split and package "
            "it as a model server."
        ),
        modality="image",
        tags=["model studio", "classification", "images"],
        chips=["Images", "Graph", "Fine-tune", "Serve"],
        source="Image folder",
        steps=[
            TemplateStepDef(key="graph", stage="model_graph", label="ResNet-18 graph", kind="model"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "graph", "graph_task": "classification"},
                label="Fine-tune",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate on test split", kind="eval"),
            TemplateStepDef(
                key="quantize",
                stage="optimization",
                config={"optimization_type": "quantization"},
                label="Int8 quantize",
                kind="optimize",
            ),
            TemplateStepDef(key="serve", stage="deployment", label="Docker model server", kind="deploy"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph saved in Model Studio."),
            TemplateInputDef(
                step="train", field="dataset_path", help="An uploaded image folder with one sub-folder per class."
            ),
        ],
        provide="A folder with one subfolder per class, or a CSV of paths and labels.",
        estimate="About 25 min on one GPU for 10,000 images · 2.1 GB memory",
    ),
    TemplateDef(
        id="tabular_classifier",
        name="Tabular model",
        summary="Classify or regress rows of a CSV with an MLP.",
        description=(
            "Train a Model Studio graph on an uploaded CSV or Parquet table, evaluate it and predict a "
            "whole dataset in batch."
        ),
        modality="tabular",
        tags=["model studio", "classification", "batch"],
        chips=["CSV", "Encode", "Train", "Eval"],
        source="CSV or Parquet table",
        steps=[
            TemplateStepDef(key="graph", stage="model_graph", label="MLP graph", kind="model"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "graph", "graph_task": "auto"},
                label="Train",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate on test split", kind="eval"),
            TemplateStepDef(key="predict", stage="batch_inference", label="Batch predictions", kind="predict"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph saved in Model Studio."),
            TemplateInputDef(
                step="train", field="dataset_path", help="An uploaded table (Datasets); the last column is the target."
            ),
        ],
        provide="A table with one row per example; the last column is the target.",
        estimate="About 2 min on the CPU for 10,000 rows",
    ),
    TemplateDef(
        id="fine_tune_and_serve",
        name="Text model fine-tune",
        summary="Fine-tune DistilGPT-2 and serve it.",
        description=(
            "Fine-tune a pretrained GPT-2 on collected text, evaluate it, quantize it to int8 and serve it "
            "on this machine."
        ),
        modality="text",
        tags=["gpt", "pretrained", "quantization", "deployment"],
        chips=["Text", "Fine-tune", "Int8", "Serve"],
        steps=[
            TemplateStepDef(key="collect", stage="data_collection", label="Collect text", kind="data"),
            TemplateStepDef(key="clean", stage="preprocessing", label="Clean", kind="prep"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "gpt", "init": "pretrained", "model_name": "distilgpt2"},
                label="DistilGPT-2 fine-tune",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate", kind="eval"),
            TemplateStepDef(
                key="quantize",
                stage="optimization",
                config={"optimization_type": "quantization"},
                label="Int8 quantize",
                kind="optimize",
            ),
            TemplateStepDef(
                key="serve",
                stage="deployment",
                config={"deployment_target": "local"},
                label="Docker model server",
                kind="deploy",
            ),
        ],
        inputs=[TemplateInputDef(step="collect", field="topic", help="The subject to collect documents about.")],
        provide="A topic to collect documents about.",
        estimate="About 20 min on one GPU",
    ),
    TemplateDef(
        id="language_model_from_scratch",
        name="Language model",
        summary="Scrape, clean, train a tokenizer and a model from scratch.",
        description=(
            "Collect text on a topic, clean it, train a tokenizer and a small GPT, evaluate it and quantize it to int8."
        ),
        modality="text",
        tags=["gpt", "tokenizer", "scratch", "quantization"],
        chips=["Scrape", "Tokenizer", "Train", "Int8"],
        steps=[
            TemplateStepDef(key="collect", stage="data_collection", label="Collect text", kind="data"),
            TemplateStepDef(key="clean", stage="preprocessing", label="Clean", kind="prep"),
            TemplateStepDef(key="tokenizer", stage="tokenization", label="Train a tokenizer", kind="tokenize"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "gpt", "init": "scratch"},
                label="Small GPT from scratch",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate", kind="eval"),
            TemplateStepDef(
                key="quantize",
                stage="optimization",
                config={"optimization_type": "quantization"},
                label="Int8 quantize",
                kind="optimize",
            ),
        ],
        inputs=[TemplateInputDef(step="collect", field="topic", help="The subject to collect documents about.")],
        provide="A topic to collect documents about.",
        estimate="About 12 min on one GPU for 1 MB of text",
    ),
    TemplateDef(
        id="time_series_forecaster",
        name="Time-series forecaster",
        summary="Windows of a series into a TCN that forecasts the next values.",
        description=(
            "Cut a series into windows, train a TCN graph from Model Studio to forecast the next values and "
            "evaluate it with MASE and sMAPE."
        ),
        modality="time_series",
        tags=["model studio", "forecasting", "time series"],
        chips=["Series", "Window", "Train", "Eval"],
        source="CSV or Parquet series",
        steps=[
            TemplateStepDef(key="window", stage="featurize", config={"modality": "timeseries"}, label="Windows"),
            TemplateStepDef(key="graph", stage="model_graph", label="TCN forecaster graph", kind="model"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "graph", "graph_task": "regression"},
                label="Train",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate (MASE, sMAPE)", kind="eval"),
        ],
        inputs=[
            TemplateInputDef(
                step="window", field="dataset_path", help="An uploaded series: one row per time step, numeric columns."
            ),
            TemplateInputDef(
                step="graph", field="model_graph", help="A graph saved in Model Studio (the TCN forecaster template)."
            ),
        ],
        provide="A table with one row per time step; the last numeric column is forecast unless you pick another.",
        estimate="About 2 min on the CPU for 10,000 steps",
    ),
    TemplateDef(
        id="anomaly_detector",
        name="Anomaly detector",
        summary="Autoencoder trained on normal data; flags outliers.",
        description="Train an autoencoder on normal rows and flag rows it reconstructs badly.",
        modality="tabular",
        chips=["CSV", "Scale", "AE", "Threshold"],
        steps=[
            TemplateStepDef(key="graph", stage="model_graph", label="Autoencoder graph", kind="model"),
            TemplateStepDef(key="train", stage="training", config={"model_type": "graph"}, kind="train"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph saved in Model Studio."),
            TemplateInputDef(step="train", field="dataset_path", help="An uploaded table of normal rows."),
        ],
        disabled_reason="Coming soon",
    ),
    TemplateDef(
        id="object_detection",
        name="Object detection",
        summary="Boxes and labels with a detection head.",
        description="Train a detector that draws boxes and labels on images.",
        modality="image",
        chips=["Images", "Boxes", "Train"],
        steps=[
            TemplateStepDef(key="graph", stage="model_graph", label="Detection graph", kind="model"),
            TemplateStepDef(key="train", stage="training", config={"model_type": "graph"}, kind="train"),
        ],
        inputs=[
            TemplateInputDef(step="graph", field="model_graph", help="A graph saved in Model Studio."),
            TemplateInputDef(step="train", field="dataset_path", help="Images with box annotations."),
        ],
        disabled_reason="Coming soon",
    ),
    TemplateDef(
        id="keyword_spotting",
        name="Keyword spotting",
        summary="Short audio clips into mel spectrograms and a small CNN.",
        description=(
            "Turn short WAV clips into log-mel spectrograms, train a small CNN from Model Studio to spot keywords, "
            "evaluate it and package it as a model server that takes raw WAV clips."
        ),
        modality="audio",
        tags=["model studio", "classification", "audio"],
        chips=["Audio", "Mel", "Train", "Serve"],
        source="Folder of WAV clips",
        steps=[
            TemplateStepDef(key="mel", stage="featurize", config={"modality": "audio"}, label="Mel spectrograms"),
            TemplateStepDef(key="graph", stage="model_graph", label="Small CNN graph", kind="model"),
            TemplateStepDef(
                key="train",
                stage="training",
                config={"model_type": "graph", "graph_task": "classification"},
                label="Train",
                kind="train",
            ),
            TemplateStepDef(key="evaluate", stage="evaluation", label="Evaluate", kind="eval"),
            TemplateStepDef(key="serve", stage="deployment", label="Docker model server (WAV in)", kind="deploy"),
        ],
        inputs=[
            TemplateInputDef(
                step="mel", field="dataset_path", help="An uploaded folder of WAV clips, one sub-folder per keyword."
            ),
            TemplateInputDef(
                step="graph",
                field="model_graph",
                help="A graph saved in Model Studio (the small ResNet CNN template, one output per keyword).",
            ),
        ],
        provide="A folder with one sub-folder of short WAV clips per keyword (and one for silence or other words).",
        estimate="About 3 min on the CPU for 2,000 one-second clips",
    ),
]


# --- responses -----------------------------------------------------------------------------------------------------


class TemplateStep(BaseModel):
    key: str
    stage: str = Field(description="Stage id from GET /pipelines/stages")
    name: str = Field(description="Stage name, as the catalog gives it")
    color: str | None = None
    config: dict[str, Any] = Field(default_factory=dict, description="Settings the template sets")
    label: str = Field(description="What the step does in this template")
    kind: str | None = Field(None, description="Short role of the step (train, eval, deploy, ...)")


class TemplateInput(BaseModel):
    step: str
    stage: str
    field: str
    label: str = Field(description="Field label from the stage catalog")
    help: str


class PipelineTemplate(BaseModel):
    id: str
    name: str
    description: str
    modality: str
    modality_label: str
    icon: str = Field(description="Name of the icon the UI draws for it: its modality's")
    tags: list[str]
    steps: list[TemplateStep]
    inputs: list[TemplateInput]
    disabled: bool = False
    disabled_reason: str | None = None
    summary: str = Field(description="One line for the gallery card")
    chips: list[str] = Field(description="Short words for the card header")
    source: str | None = Field(default=None, description="The data the pipeline starts from, shown before the steps")
    provide: str | None = Field(default=None, description="What the user gives, in a sentence")
    estimate: str | None = Field(default=None, description="Rough time and memory of a run")


class Modality(BaseModel):
    id: str
    label: str


class TemplateGallery(BaseModel):
    templates: list[PipelineTemplate]
    modalities: list[Modality] = Field(description="Filters for the gallery, in display order")


class BuilderStage(BaseModel):
    id: str = Field(description="New stage id for the pipeline canvas")
    type: str = Field(description="Stage id from GET /pipelines/stages")
    name: str
    config: dict[str, Any]


class InstantiatedTemplate(BaseModel):
    template_id: str
    stages: list[BuilderStage] = Field(description="Stages in run order, with the catalog defaults filled in")


class TemplateNotFound(LookupError):
    """No template with this id."""


# --- catalog helpers -----------------------------------------------------------------------------------------------


def _catalog() -> dict[str, dict[str, Any]]:
    return {stage["id"]: stage for stage in stage_catalog()}


def _fields(stage: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f["key"]: f for f in [*stage.get("fields", []), *stage.get("advancedFields", [])]}


def check_templates(templates: list[TemplateDef] | None = None) -> list[str]:
    """Problems of the templates against the stage catalog; empty when every template is usable."""
    catalog = _catalog()
    problems: list[str] = []
    for template in templates if templates is not None else TEMPLATES:
        where = f"template {template.id}"
        if template.modality not in MODALITY_LABELS:
            problems.append(f"{where}: unknown modality {template.modality!r}")
        keys = [step.key for step in template.steps]
        if len(set(keys)) != len(keys):
            problems.append(f"{where}: step keys repeat")
        produced: set[str] = set()
        given = {(i.step, i.field) for i in template.inputs}
        for step in template.steps:
            stage = catalog.get(step.stage)
            if stage is None:
                problems.append(f"{where}: unknown stage {step.stage!r}")
                continue
            fields = _fields(stage)
            for key, value in step.config.items():
                field = fields.get(key)
                if field is None:
                    problems.append(f"{where}: stage {step.stage} has no field {key!r}")
                elif field.get("options") and value not in {o["value"] for o in field["options"]}:
                    problems.append(f"{where}: {step.stage}.{key} = {value!r} is not one of its options")
            for key, field in fields.items():
                needs_value = field.get("required") and field.get("default") is None and field.get("type") != "artifact"
                if needs_value and key not in step.config and (step.key, key) not in given:
                    problems.append(f"{where}: {step.stage}.{key} is required; set it or list it in inputs")
            # A required kind comes from an earlier step, or from an input field of this step that accepts it.
            supplied = {kind for (s, k) in given if s == step.key for kind in fields.get(k, {}).get("accept", [])}
            for kind in stage.get("requires", []):
                if kind not in produced and kind not in supplied:
                    problems.append(f"{where}: {step.stage} needs {kind} from an earlier step or an input")
            produced.update(p["kind"] for p in stage.get("produces", []))
        for item in template.inputs:
            owner = next((s for s in template.steps if s.key == item.step), None)
            if owner is None:
                problems.append(f"{where}: input names unknown step {item.step!r}")
            elif owner.stage in catalog and item.field not in _fields(catalog[owner.stage]):
                problems.append(f"{where}: input {item.step}.{item.field} is not a field of {owner.stage}")
    return problems


def _describe(template: TemplateDef, catalog: dict[str, dict[str, Any]]) -> PipelineTemplate:
    steps = {s.key: s for s in template.steps}
    return PipelineTemplate(
        id=template.id,
        name=template.name,
        description=template.description,
        modality=template.modality,
        modality_label=MODALITY_LABELS.get(template.modality, template.modality),
        icon=modality_icon(template.modality),
        tags=template.tags,
        steps=[
            TemplateStep(
                key=s.key,
                stage=s.stage,
                name=catalog[s.stage]["name"],
                color=catalog[s.stage].get("color"),
                config=s.config,
                label=s.label or catalog[s.stage]["name"],
                kind=s.kind,
            )
            for s in template.steps
        ],
        inputs=[
            TemplateInput(
                step=i.step,
                stage=steps[i.step].stage,
                field=i.field,
                label=_fields(catalog[steps[i.step].stage])[i.field].get("label", i.field),
                help=i.help,
            )
            for i in template.inputs
        ],
        disabled=template.disabled_reason is not None,
        disabled_reason=template.disabled_reason,
        summary=template.summary or template.description,
        chips=template.chips,
        source=template.source,
        provide=template.provide,
        estimate=template.estimate,
    )


def _find(template_id: str) -> TemplateDef:
    for template in TEMPLATES:
        if template.id == template_id:
            return template
    raise TemplateNotFound(f"No pipeline template '{template_id}'")


def gallery() -> TemplateGallery:
    catalog = _catalog()
    used = {t.modality for t in TEMPLATES}
    return TemplateGallery(
        templates=[_describe(t, catalog) for t in TEMPLATES],
        modalities=[Modality(id=m, label=label) for m, label in MODALITY_LABELS.items() if m in used],
    )


def get_template(template_id: str) -> PipelineTemplate:
    return _describe(_find(template_id), _catalog())


def instantiate(template_id: str) -> InstantiatedTemplate:
    """Builder stages for the template: catalog defaults, then the template's settings."""
    template = _find(template_id)
    if template.disabled_reason:
        raise ValueError(f"Template '{template_id}' is not available yet: {template.disabled_reason}")
    catalog = _catalog()
    stages: list[BuilderStage] = []
    for step in template.steps:
        stage = catalog[step.stage]
        defaults = {key: f["default"] for key, f in _fields(stage).items() if f.get("default") is not None}
        stages.append(
            BuilderStage(
                id=f"{step.stage}-{uuid4().hex[:8]}",
                type=step.stage,
                name=stage["name"],
                config={**defaults, **step.config},
            )
        )
    return InstantiatedTemplate(template_id=template.id, stages=stages)
