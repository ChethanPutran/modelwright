"""Request and response models of the workspace routes (contracts from docs/design/d21)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract
from backend.api.schemas.notifications import ObjectRef


class SidebarStatus(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"label": "3 machines · 1 of 6 GPUs busy", "tone": "success"}
    label: str = Field(description="compute and how busy it is, e.g. '3 machines · 1 of 6 GPUs busy'")
    tone: Literal["success", "warning", "error", "neutral"] = Field(description="colour of the status dot")


class SidebarSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "counts": {
            "datasets": 5,
            "data-pipelines": 2,
            "data-sources": 3,
            "labeling": 760,
            "builder": 3,
            "studio": 2,
            "automations": 4,
            "recipes": 2,
            "runs": 12,
            "sweeps": 1,
            "checkpoints": 18,
            "models": 4,
            "evaluation": 3,
            "deployments": 1,
            "batch": 1,
            "artifacts": 31,
        },
        "status": SidebarStatus.EXAMPLE,
        "executor": {"label": "Local · 2 workers idle", "tone": "success"},
    }
    counts: dict[str, int] = Field(
        description="count shown next to a sidebar item, by item id (navigation/sections.js)"
    )
    status: SidebarStatus
    executor: SidebarStatus = Field(
        description="where pipeline steps run and how busy the workers are, e.g. 'Local · 2 workers idle' "
        "(footer of the projects home sidebar)"
    )


class OnboardingChecklist(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "done": 0,
        "total": 3,
        "steps": [
            {
                "id": "create_project",
                "number": 1,
                "title": "Create a project",
                "description": "A project keeps data, models and runs together.",
                "cta_label": "Create Project",
                "target": "new_project",
                "done": False,
            },
            {
                "id": "add_data",
                "number": 2,
                "title": "Add data",
                "description": "Upload files, connect storage or import from Hugging Face.",
                "cta_label": "Add Data",
                "target": "data_sources",
                "done": False,
            },
            {
                "id": "run_pipeline",
                "number": 3,
                "title": "Run a pipeline",
                "description": "Pick a template or build one on the canvas.",
                "cta_label": "Open Templates",
                "target": "templates",
                "done": False,
            },
        ],
        "tour_url": "https://modelwright.dev/docs/tour",
        "dismissed": False,
        "dismissed_at": None,
        "tour_completed": False,
        "tour_completed_at": None,
    }
    steps: list[OnboardingStep]
    done: int
    total: int
    tour_url: str | None = Field(
        None, description="an external product tour ('New here?' card); null: the UI starts its own tour"
    )
    dismissed: bool = Field(
        False,
        description="the caller skipped the first-run page (POST /onboarding/dismiss); it no longer opens by itself",
    )
    dismissed_at: datetime | None = Field(None, description="when the caller skipped it")
    tour_completed: bool = Field(
        False,
        description="the caller finished or skipped the product tour (POST /onboarding/tour/complete); "
        "it no longer starts by itself",
    )
    tour_completed_at: datetime | None = Field(None, description="when the caller first finished or skipped the tour")


class OnboardingStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "add_data",
        "number": 2,
        "title": "Add data",
        "description": "Upload files, connect storage or import from Hugging Face.",
        "cta_label": "Add Data",
        "target": "data_sources",
        "done": False,
    }
    id: str
    number: int
    title: str
    description: str
    cta_label: str
    target: Literal["new_project", "data_sources", "templates"] = Field(description="page key the UI maps to a route")
    done: bool


class TourScreen(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"title": "Welcome", "text": "A short look around."}
    title: str
    text: str


class TourInstruction(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"text": "Click Upload…", "controls": ["Upload"]}
    text: str
    controls: list[str] = Field(
        [], description="names of the buttons or fields it is about; the first one on screen is marked with its number"
    )


class TourFeature(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "target": "datasets",
        "page": "datasets",
        "title": "Datasets",
        "text": "Your data.",
        "how": [TourInstruction.EXAMPLE],
    }
    target: str = Field(description="key of the element the UI highlights; for a sidebar row, the row's id")
    page: str | None = Field(None, description="id of the page the UI opens for it; null stays on the current page")
    title: str
    text: str
    how: list[TourInstruction] = Field([], description="how to create or use it, in order")


class TourStep(TourFeature):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "target": "data",
        "page": "datasets",
        "title": "Data",
        "text": "Upload and prepare your datasets.",
        "how": [],
        "features": [TourFeature.EXAMPLE],
    }
    features: list[TourFeature] = Field(
        [], description="a section's features, each a step after it; the section can be skipped as a whole"
    )


StoryDrawing = Literal[
    "night_sky",
    "transit",
    "many_stars",
    "wells",
    "survey",
    "galaxies",
    "noise_to_galaxy",
    "jellyfish",
    "noise_to_film",
    "ship_at_sea",
    "logbook",
    "street",
    "picture_to_words",
    "storm_radar",
    "clip_to_cubes",
    "power_grid",
    "messages",
    "forest_camera",
    "clip_and_question",
    "rover_target",
    "trial_and_error",
    "arm_and_block",
    "show_and_copy",
    "hot_plate",
    "network_and_law",
]


class StoryPage(TourScreen):
    EXAMPLE: ClassVar[dict[str, Any]] = {"title": "The clue", "text": "A star that blinks.", "picture": "transit"}
    picture: StoryDrawing | None = Field(None, description="the drawing the UI shows")


class GuidedStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "chapter": None,
        "title": "Add training",
        "text": "Teach the model.",
        "how": [TourInstruction.EXAMPLE],
        "page": "scratch-canvas",
        "object": None,
        "stage": "training",
        "stage_label": "Open the form",
        "action": None,
        "action_label": None,
        "snippet": None,
        "done_when": "training_added",
        "if_failed": None,
        "optional": False,
    }
    chapter: str | None = Field(None, description="the part of the project the step belongs to")
    title: str
    text: str
    how: list[TourInstruction]
    page: str = Field(description="id of the page the UI opens for the step")
    object: Literal["graph", "data_pipeline", "recipe", "pipeline", "sweep", "deployment"] | None = Field(
        None, description="what to open on that page: the project's graph, or what the user made in an earlier step"
    )
    stage: str | None = Field(None, description="the stage whose form the step's button opens, filled in")
    stage_label: str | None = Field(None, description="that button's label")
    action: Literal["download_data", "fill_data_pipeline", "open_sweep_form", "send_request"] | None = Field(
        None, description="what the step's button does, with the project's `materials`"
    )
    action_label: str | None = Field(None, description="that button's label")
    snippet: str | None = Field(None, description="text the user copies into the page")
    done_when: (
        Literal[
            "featurize_added",
            "training_added",
            "evaluation_added",
            "stage_added",
            "run_started",
            "run_finished",
            "dataset_imported",
            "data_pipeline_created",
            "data_pipeline_ready",
            "dataset_built",
            "recipe_created",
            "recipe_set_up",
            "pipeline_created",
            "sweep_started",
            "sweep_finished",
            "recipe_improved",
            "rerun_finished",
            "comparison_saved",
            "model_registered",
            "model_promoted",
            "batch_finished",
            "deployment_healthy",
            "request_answered",
            "drift_measured",
            "automation_saved",
        ]
        | None
    ) = Field(
        None,
        description="what the user has to do before the next step; null: nothing. stage_added: put the step's "
        "`stage` on the pipeline (any stage, such as one a plugin adds)",
    )
    if_failed: str | None = Field(None, description="what to do when the step's work failed; null: the UI's text")
    optional: bool = Field(False, description="the user may skip from here to the next chapter")


class GuidedProject(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "hidden_planets",
        "title": "Hidden planets",
        "description": "Find planets in starlight.",
        "estimate": "about 5 minutes",
        "picture": "transit",
        "story": [StoryPage.EXAMPLE],
        "steps": [GuidedStep.EXAMPLE],
        "finish": {"title": "Done", "text": "You built it."},
    }
    id: str
    title: str
    description: str
    estimate: str
    picture: StoryDrawing = Field(description="the drawing that stands for the project")
    story: list[StoryPage] = Field(description="the problem, told before anything is created")
    steps: list[GuidedStep]
    finish: TourScreen


class GuidedMaterials(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"data_pipeline": None, "sweep": {"max_trials": 8}, "request": None}
    data_pipeline: dict[str, Any] | None = Field(None, description="a finished data pipeline document")
    sweep: dict[str, Any] | None = Field(None, description="values of the New Sweep form")
    request: dict[str, Any] | None = Field(None, description="body of a request to the deployed model")


class GuidedProjectStarted(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "guide_id": "hidden_planets",
        "project_id": "p_77ab",
        "graph_id": "mg_12",
        "stages": {"training": {"model_type": "graph", "model_graph": "mg_12"}},
        "materials": GuidedMaterials.EXAMPLE,
    }
    guide_id: str
    project_id: str
    graph_id: str | None = Field(description="the model graph the project starts with; null when it has none")
    stages: dict[str, dict[str, Any]] = Field(description="settings of the stages the user adds, by stage id")
    materials: GuidedMaterials = Field(
        description="what the steps' buttons fill in or send; names in braces such as {recipe}, here and in `stages`, "
        "stand for what the user has made by then"
    )


class ProductTour(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "welcome": TourScreen.EXAMPLE,
        "steps": [TourStep.EXAMPLE],
        "finish": {"title": "Done", "text": "Start it again from Help."},
        "finish_without_project": {"title": "Done", "text": "Create a project to begin."},
        "guided_project": GuidedProject.EXAMPLE,
        "guided_projects": [GuidedProject.EXAMPLE],
    }
    welcome: TourScreen
    steps: list[TourStep]
    finish: TourScreen
    finish_without_project: TourScreen = Field(description="the completion screen while no project is open")
    guided_project: GuidedProject = Field(description="the first of `guided_projects`, kept for older clients")
    guided_projects: list[GuidedProject] = Field(description="the projects the user can build step by step instead")


class SearchAction(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "action": "new_sweep",
        "params": {"pipeline_id": "pl_5d2e", "node_id": "train"},
    }
    action: Literal["run_pipeline", "new_sweep", "new_project", "upload_dataset"]
    params: dict[str, str]


class SearchGroup(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "runs",
        "label": "Runs",
        "items": [
            {
                "id": "6c1e5c1e-...",
                "kind": "run",
                "label": "#12 retina-finetune · training, epoch 14 of 20",
                "hint": "Running",
                "target": {"kind": "run", "id": "6c1e5c1e-...", "label": "#12"},
                "action": None,
            }
        ],
    }
    kind: Literal["actions", "runs", "models", "datasets", "pages", "people"]
    label: str = Field(description="group heading")
    items: list[SearchItem]


class SearchItem(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "act_run_pl_5d2e",
        "kind": "action",
        "label": 'Start training run from "retina-finetune"',
        "hint": None,
        "target": None,
        "action": {"action": "run_pipeline", "params": {"pipeline_id": "pl_5d2e"}},
    }
    id: str
    kind: Literal[
        "action",
        "run",
        "model_version",
        "dataset",
        "model_graph",
        "pipeline",
        "template",
        "evaluation_report",
        "person",
    ]
    label: str
    hint: str | None = Field(None, description="right-hand hint (status, type)")
    target: ObjectRef | None = Field(None, description="what to open; the UI maps kind to a route")
    action: SearchAction | None = Field(None, description="for kind 'action'")


# The Overview's activity feed as the design shows it (several events, newest first).
_ASHA = {"user_id": "u_7", "name": "Asha K", "initials": "AK"}


_CHETHAN = {"user_id": "u_6", "name": "Chethan", "initials": "CH"}


_RAVI = {"user_id": "u_8", "name": "Ravi S", "initials": "RV"}


ACTIVITY_EXAMPLE: list[dict[str, Any]] = [
    {
        "id": "ev_812",
        "actor": _ASHA,
        "verb": "model_promoted",
        "text": "Asha promoted retina-classifier v3 to production",
        "target": {"kind": "model_version", "id": "m_retina:3", "label": "retina-classifier v3"},
        "created_at": "2026-12-18T10:10:00+05:30",
    },
    {
        "id": "ev_809",
        "actor": _CHETHAN,
        "verb": "run_started",
        "text": "Chethan started run #12 from the canvas",
        "target": {"kind": "run", "id": "e12...", "label": "#12"},
        "created_at": "2026-12-18T09:10:00+05:30",
    },
    {
        "id": "ev_801",
        "actor": _CHETHAN,
        "verb": "sweep_finished",
        "text": 'Sweep "lr × batch" finished 24 trials',
        "target": {"kind": "sweep", "id": "sw_3", "label": "lr × batch"},
        "created_at": "2026-12-17T18:20:00+05:30",
    },
    {
        "id": "ev_795",
        "actor": _RAVI,
        "verb": "dataset_uploaded",
        "text": "Ravi uploaded dataset fundus-2025 (8,412 images)",
        "target": {"kind": "dataset", "id": "ds_fundus", "label": "fundus-2025"},
        "created_at": "2026-12-14T15:40:00+05:30",
    },
    {
        "id": "ev_791",
        "actor": _ASHA,
        "verb": "comment_added",
        "text": "Asha commented on the evaluation report",
        "target": {"kind": "evaluation_report", "id": "ev_rep_3", "label": "retina-classifier v3"},
        "created_at": "2026-12-14T11:05:00+05:30",
    },
]


# The notifications popover as the design shows it: today's unread items in the order shown, then earlier ones.
NOTIFICATIONS_EXAMPLE: list[dict[str, Any]] = [
    {
        "id": "n_3310",
        "kind": "drift_warning",
        "category": "alert",
        "severity": "warning",
        "title": "Drift warning · retina-classifier v3",
        "text": 'Input "brightness" drifted (PSI 0.24). Warning.',
        "actor": None,
        "target": {"kind": "deployment", "id": "d_42", "label": "retina-classifier v3"},
        "project_id": "p_3f9a1c2b7d10",
        "read": False,
        "created_at": "2026-12-18T09:12:00+05:30",
    },
    {
        "id": "n_3309",
        "kind": "mention",
        "category": "mention",
        "severity": "info",
        "title": "Asha mentioned you",
        "text": 'On "Classifier head": "@Chethan adding dropout now."',
        "actor": _ASHA,
        "target": {"kind": "comment", "id": "c_77", "label": "Classifier head"},
        "project_id": "p_3f9a1c2b7d10",
        "read": False,
        "created_at": "2026-12-18T10:51:00+05:30",
    },
    {
        "id": "n_3305",
        "kind": "run_finished",
        "category": "info",
        "severity": "success",
        "title": "Run #12 finished",
        "text": "retina-finetune · val accuracy 0.905 · 1 h 9 m",
        "actor": None,
        "target": {"kind": "run", "id": "e12...", "label": "#12"},
        "project_id": "p_3f9a1c2b7d10",
        "read": False,
        "created_at": "2026-12-18T11:40:00+05:30",
    },
    {
        "id": "n_3301",
        "kind": "run_failed",
        "category": "alert",
        "severity": "error",
        "title": "Run #10 failed",
        "text": "Training ran out of GPU memory at batch 64.",
        "actor": None,
        "target": {"kind": "run", "id": "e10...", "label": "#10"},
        "project_id": "p_3f9a1c2b7d10",
        "read": False,
        "created_at": "2026-12-18T08:03:00+05:30",
    },
    {
        "id": "n_3288",
        "kind": "sweep_finished",
        "category": "info",
        "severity": "success",
        "title": "Sweep finished",
        "text": '"lr × batch × LoRA rank": 24 trials, best 0.912',
        "actor": None,
        "target": {"kind": "sweep", "id": "sw_3", "label": "lr × batch × LoRA rank"},
        "project_id": "p_3f9a1c2b7d10",
        "read": True,
        "created_at": "2026-12-17T16:20:00+05:30",
    },
    {
        "id": "n_3275",
        "kind": "export_ready",
        "category": "info",
        "severity": "info",
        "title": "Export ready",
        "text": "retina-classifier v3 · ONNX · 44.6 MB",
        "actor": None,
        "target": {"kind": "artifact", "id": "art_onnx_3", "label": "retina-classifier v3 · ONNX"},
        "project_id": "p_3f9a1c2b7d10",
        "read": True,
        "created_at": "2026-12-14T12:30:00+05:30",
    },
]


# The command palette's results for "train", as the design shows them.
SEARCH_EXAMPLE: list[dict[str, Any]] = [
    {
        "kind": "actions",
        "label": "Actions",
        "items": [
            {
                "id": "act_run_pl_5d2e",
                "kind": "action",
                "label": 'Start training run from "retina-finetune"',
                "hint": "⌘R",
                "target": None,
                "action": {"action": "run_pipeline", "params": {"pipeline_id": "pl_5d2e"}},
            },
            {
                "id": "act_sweep_pl_5d2e",
                "kind": "action",
                "label": "New hyperparameter sweep on Training…",
                "hint": None,
                "target": None,
                "action": {"action": "new_sweep", "params": {"pipeline_id": "pl_5d2e", "node_id": "train"}},
            },
        ],
    },
    {
        "kind": "runs",
        "label": "Runs",
        "items": [
            {
                "id": "e12...",
                "kind": "run",
                "label": "#12 retina-finetune · training, epoch 14 of 20",
                "hint": "Running",
                "target": {"kind": "run", "id": "e12...", "label": "#12"},
                "action": None,
            },
            {
                "id": "e11...",
                "kind": "run",
                "label": "#11 retina-finetune · trained 1 h 12 m",
                "hint": "Completed",
                "target": {"kind": "run", "id": "e11...", "label": "#11"},
                "action": None,
            },
        ],
    },
    {
        "kind": "models",
        "label": "Models and data",
        "items": [
            {
                "id": "m_retina:3",
                "kind": "model_version",
                "label": "retina-classifier v3 · trained on fundus-2025",
                "hint": "Model",
                "target": {"kind": "model_version", "id": "m_retina:3", "label": "retina-classifier v3"},
                "action": None,
            },
            {
                "id": "ds_fundus:train",
                "kind": "dataset",
                "label": "fundus-2025 · train split",
                "hint": "Dataset",
                "target": {"kind": "dataset", "id": "ds_fundus", "label": "fundus-2025"},
                "action": None,
            },
        ],
    },
    {
        "kind": "pages",
        "label": "Pages",
        "items": [
            {
                "id": "tpl_tabular",
                "kind": "template",
                "label": "Templates › Train a tabular model",
                "hint": None,
                "target": None,
                "action": None,
            },
            {
                "id": "ev_rep_leak",
                "kind": "evaluation_report",
                "label": "Evaluation report · training set leakage check",
                "hint": None,
                "target": {"kind": "evaluation_report", "id": "ev_rep_leak", "label": "training set leakage check"},
                "action": None,
            },
        ],
    },
]
