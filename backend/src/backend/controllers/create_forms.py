"""The fields of the "New …" dialogs (ISS-0208): recipes, sweeps, labeling tasks and registered models.

Choices come from the request contracts' ``Literal`` fields and the backend's registries (metrics, model tasks,
training settings) so the screens hardcode none; the project's objects are named by ``source``."""

from __future__ import annotations

from backend.api.schemas.data_sources import StorageConnectionCreate
from backend.api.schemas.forms import CreateForm, FormField, FormOption, literal_options
from backend.api.schemas.labeling import LabelingTaskCreate
from backend.api.schemas.models import ModelVersionCreate
from backend.api.schemas.sweeps import SweepCreate, SweepCreateObjective, SweepCreatePruner, SweepParameter
from backend.core.features.data_sources import providers as data_source_providers
from backend.core.features.registry.service import NAME_MAX_CHARS, TASK_LABELS
from backend.core.features.sweeps.service import MAX_PARALLEL_TRIALS, MAX_TRIALS
from backend.core.features.sweeps.space import UNSEARCHABLE_KEYS
from backend.core.features.training import recipes
from backend.core.pipeline.engine.run_insights import LOWER_IS_BETTER, METRIC_LABELS

DEFAULT_MAX_TRIALS = 20
DEFAULT_PARALLEL_TRIALS = 2
DEFAULT_WARMUP_EPOCHS = 2
DEFAULT_SWEEP_METRIC = "val_loss"


def recipe_form() -> CreateForm:
    return CreateForm(
        fields=[
            FormField(key="name", label="Name", type="text", required=True),
            FormField(
                key="model_graph_id",
                label="Model graph",
                type="select",
                source="model_graphs",
                help="Optional; a recipe can also be bound to a graph later",
            ),
            FormField(key="dataset_id", label="Dataset", type="select", source="datasets", help="Optional"),
        ]
    )


def _pruner_kinds() -> list[str]:
    return [str(o.value) for o in literal_options(SweepCreatePruner, "kind")]


def _setting_options() -> list[FormOption]:
    """The recipe settings a sweep can vary (not those in ``UNSEARCHABLE_KEYS``). Two settings may share a label ('Task' of a text model and of a graph),
    so a repeated label is followed by its key (ISS-0258)."""
    keys = recipes.setting_keys() - UNSEARCHABLE_KEYS
    fields = [f for f in recipes.training_fields() if f["key"] in keys]
    labels = [str(f.get("label") or f["key"]) for f in fields]
    return [
        FormOption(value=f["key"], label=f"{label} ({f['key']})" if labels.count(label) > 1 else label)
        for f, label in zip(fields, labels, strict=True)
    ]


def sweep_form() -> CreateForm:
    metric = DEFAULT_SWEEP_METRIC
    return CreateForm(
        fields=[
            FormField(key="name", label="Name", type="text", required=True),
            FormField(key="recipe_id", label="Recipe", type="select", source="recipes", required=True),
            FormField(
                key="pipeline_id",
                label="Pipeline (optional)",
                type="select",
                source="pipelines",
                help="Run each trial as a saved pipeline whose training step names the recipe; empty runs the recipe alone",
            ),
            FormField(
                key="strategy",
                label="Strategy",
                type="select",
                options=literal_options(SweepCreate, "strategy"),
                default="random",
                required=True,
            ),
            FormField(
                key="objective.metric",
                label="Objective",
                type="select",
                options=[FormOption(value=k, label=v) for k, v in METRIC_LABELS.items()],
                default=metric,
                required=True,
            ),
            FormField(
                key="objective.direction",
                label="Direction",
                type="select",
                options=literal_options(SweepCreateObjective, "direction"),
                default="minimize" if metric in LOWER_IS_BETTER else "maximize",
                required=True,
            ),
            FormField(
                key="max_trials",
                label="Trials",
                type="number",
                default=DEFAULT_MAX_TRIALS,
                min=1,
                max=MAX_TRIALS,
                required=True,
            ),
            FormField(
                key="parallel_trials",
                label="In parallel",
                type="number",
                default=DEFAULT_PARALLEL_TRIALS,
                min=1,
                max=MAX_PARALLEL_TRIALS,
                required=True,
            ),
            FormField(
                key="pruner.kind",
                label="Pruner",
                type="select",
                options=literal_options(SweepCreatePruner, "kind"),
                default="median",
                required=True,
            ),
            FormField(
                key="pruner.warmup_epochs",
                label="Warm-up epochs",
                type="number",
                default=DEFAULT_WARMUP_EPOCHS,
                min=0,
                required=True,
                show_when={"pruner.kind": [k for k in _pruner_kinds() if k != "none"]},
            ),
            FormField(
                key="search_space",
                label="Search space",
                type="rows",
                default=[],
                required=True,
                help="choice: list values; the other kinds: low and high",
                item_fields=[
                    FormField(key="key", label="Setting", type="select", options=_setting_options(), required=True),
                    FormField(
                        key="kind",
                        label="Kind",
                        type="select",
                        options=literal_options(SweepParameter, "kind"),
                        default="choice",
                        required=True,
                    ),
                    FormField(key="values", label="Values", type="tags"),
                    FormField(key="low", label="Low", type="number"),
                    FormField(key="high", label="High", type="number"),
                ],
            ),
        ]
    )


def labeling_form() -> CreateForm:
    return CreateForm(
        fields=[
            FormField(key="name", label="Name", type="text", required=True),
            FormField(key="dataset_id", label="Dataset", type="select", source="datasets", required=True),
            FormField(key="task_label", label="Question", type="text", required=True, help="What the labeler answers"),
            FormField(key="classes", label="Classes", type="tags", default=[], required=True),
            FormField(
                key="tools",
                label="Tools",
                type="multiselect",
                options=literal_options(LabelingTaskCreate, "tools"),
                default=["class"],
                required=True,
            ),
            FormField(
                key="queue_order",
                label="Queue order",
                type="select",
                options=literal_options(LabelingTaskCreate, "queue_order"),
                default="sequential",
                required=True,
                help="uncertainty needs a suggestion model",
            ),
            FormField(key="suggestion_model", label="Suggestion model", type="select", source="model_artifacts"),
        ]
    )


def model_form() -> CreateForm:
    return CreateForm(
        fields=[
            FormField(
                key="name",
                label="Name",
                type="text",
                required=True,
                help=f"lowercase words joined by hyphens, up to {NAME_MAX_CHARS} characters",
            ),
            FormField(
                key="task",
                label="Task",
                type="select",
                options=[FormOption(value=k, label=v) for k, v in TASK_LABELS.items()],
                required=True,
            ),
            FormField(key="description", label="Description", type="text"),
            FormField(
                key="model_uri",
                label="First version",
                type="select",
                source="model_artifacts",
                help="Optional; a model written by a run of this project",
            ),
        ]
    )


def version_form() -> CreateForm:
    return CreateForm(
        fields=[
            FormField(key="model_uri", label="Model", type="select", source="model_artifacts", required=True),
            FormField(key="stage", label="Stage", type="select", options=literal_options(ModelVersionCreate, "stage")),
            FormField(key="description", label="Description", type="text"),
        ]
    )


def connection_form() -> CreateForm:
    storage = [
        FormOption(value=p["id"], label=p["name"])
        for p in data_source_providers.providers()
        if p["kind"] == "storage" and p["status"] == "available"
    ]
    return CreateForm(
        fields=[
            FormField(key="provider_id", label="Storage", type="select", options=storage, default="s3", required=True),
            FormField(
                key="uri",
                label="Location",
                type="text",
                required=True,
                help="s3://bucket/prefix, gs://bucket/prefix, az://container/prefix, or an absolute folder under the data or input folders",
            ),
            FormField(
                key="access",
                label="Access",
                type="select",
                options=literal_options(
                    StorageConnectionCreate, "access", {"read_only": "Read only", "read_write": "Read and write"}
                ),
                default="read_only",
                required=True,
            ),
            FormField(
                key="secret_name",
                label="Credentials secret",
                type="select",
                source="secrets",
                help="S3: ACCESS_KEY_ID:SECRET_ACCESS_KEY. GCS: service-account JSON. Azure: connection string. Add it under Secrets first; the value is never shown.",
            ),
        ]
    )


def labeling_edit_form() -> CreateForm:
    """Rename a task, change its question, add classes (existing classes cannot change)."""
    return CreateForm(
        fields=[
            FormField(key="name", label="Name", type="text", required=True),
            FormField(key="task_label", label="Question", type="text", required=True, help="What the labeler answers"),
            FormField(
                key="classes",
                label="Classes",
                type="tags",
                required=True,
                help="Add classes at the end; existing ones keep their name and order",
            ),
        ]
    )


def sweep_rename_form() -> CreateForm:
    return CreateForm(fields=[FormField(key="name", label="Name", type="text", required=True)])
