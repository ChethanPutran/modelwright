"""Request and response models of the assistant routes (d21 "Assistant"): conversations bound to a pipeline draft or
a model graph, their messages, and the proposals a reply carries. Proposals are data only: the builder applies them
client-side after the user accepts them, and records the decision with PATCH .../proposals/{id}."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract

ContextKind = Literal["pipeline", "model_graph", "page"]


class AssistantPage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"path": "/runs/8f2c/failure", "title": "Failed run"}
    path: str = Field(max_length=1000, description="address of the open screen in the app, with its query")
    title: str = Field("", max_length=200, description="the screen's title")


class AssistantContext(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "pipeline",
        "pipeline": {"name": "retina-grading", "nodes": [], "edges": []},
        "graph_id": None,
        "dataset_ids": ["ds_fundus2025"],
        "page": None,
    }
    kind: ContextKind = Field(description="page: asked from the button every screen has")
    pipeline: dict[str, Any] | None = Field(
        None, description="same shape as config.pipeline_json in POST /pipelines/execute"
    )
    graph_id: str | None = Field(None)
    dataset_ids: list[str] | None = Field(None, description="datasets attached as context")
    page: AssistantPage | None = Field(None, description="the screen the user is looking at (kind page)")


class AssistantConversation(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ac_91b2",
        "title": "retina-grading · new pipeline",
        "context_kind": "pipeline",
        "created_at": "2026-12-18T11:00:00Z",
        "updated_at": "2026-12-18T11:02:30Z",
        "messages": [],
    }
    id: str
    title: str
    context_kind: ContextKind
    created_at: datetime
    updated_at: datetime
    messages: list[AssistantMessage]


class AssistantConversationInput(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "context": {
            "kind": "pipeline",
            "pipeline": {"name": "retina-grading", "nodes": [], "edges": []},
            "graph_id": None,
        }
    }
    context: AssistantContext


class AssistantDraftStep(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "finetune_1",
        "name": "Fine-tune ResNet-18",
        "type": "finetuning",
        "summary": "ImageNet weights · 20 ep",
        "role": "transform",
        "config": {"model_name": "resnet18", "num_epochs": 20},
        "depends_on": ["split_1"],
        "action": "add",
    }
    id: str
    name: str
    type_: str = Field(description="stage id from GET /pipelines/stages", alias="type")
    summary: str | None = Field(None, description="one line under the name on the canvas, from the config")
    role: Literal["source", "transform", "split", "output"] = Field(
        "transform", description="what the step does to the data; colours its card as in data pipelines"
    )
    config: dict[str, Any] = Field(description="stage config, validated against the stage config model")
    depends_on: list[str]
    action: Literal["add", "update", "remove"]


class AssistantEvidence(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "kind": "dataset",
        "label": "fundus-2025 has 5 classes, imbalanced (Proliferative 3%)",
        "dataset_id": "ds_fundus2025",
        "files": None,
    }
    kind: Literal["dataset", "file_list", "validation", "stage_catalog"]
    label: str
    dataset_id: str | None = Field(None)
    files: list[str] | None = Field(None, description="for 'Show Files' (capped, e.g. 200)")


class AssistantMessage(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "am_3",
        "role": "assistant",
        "text": "The model expects 3-channel images, but 212 files in the dataset are greyscale (1 channel). Converting them to RGB in the Resize step fixes it.",
        "created_at": "2026-12-18T11:02:30Z",
        "proposals": [
            {
                "id": "ap_2",
                "kind": "fix",
                "title": "Convert greyscale images to RGB",
                "status": "pending",
                "steps": [
                    {
                        "id": "resize_1",
                        "name": "Resize + augment",
                        "type": "preprocessing",
                        "config": {"to_rgb": True},
                        "depends_on": ["clean_1"],
                        "action": "update",
                    }
                ],
                "problems": [],
            }
        ],
        "based_on": [
            {
                "kind": "file_list",
                "label": "212 greyscale files in fundus-2025",
                "dataset_id": "ds_fundus2025",
                "files": ["grade0/img_0012.png"],
            }
        ],
        "suggestions": ["Show the class balance", "Use a ViT instead"],
    }
    id: str
    role: Literal["user", "assistant"]
    text: str
    created_at: datetime
    proposals: list[AssistantProposal]
    based_on: list[AssistantEvidence] = Field(description="'Based on: …'")
    suggestions: list[str] = Field(description="follow-up chips")


class AssistantMessageInput(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "text": "Why is the Fine-tune step red?",
        "context": {
            "kind": "pipeline",
            "pipeline": {"nodes": [], "edges": []},
            "graph_id": None,
            "dataset_ids": ["ds_fundus2025"],
        },
        "focus_step": "finetune_1",
    }
    text: str = Field(min_length=1, max_length=8000, description="1..8000 chars")
    context: AssistantContext = Field(description="canvas state now")
    focus_step: str | None = Field(None, description="step id the question is about (e.g. clicking a red step)")


class AssistantProposal(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "ap_1",
        "kind": "draft_pipeline",
        "title": "Retina grading pipeline",
        "status": "pending",
        "steps": [
            {
                "id": "split_1",
                "name": "Split",
                "type": "preprocessing",
                "config": {"split": "stratified", "ratios": [0.8, 0.1, 0.1]},
                "depends_on": ["resize_1"],
                "action": "add",
            }
        ],
        "problems": [
            {
                "step_id": "finetune_1",
                "message": "212 greyscale files; the model expects 3 channels",
                "severity": "error",
            }
        ],
        "rationale": "ResNet-18 because 8k images is small for a ViT; stratified split because the classes are uneven.",
    }
    id: str
    kind: Literal["draft_pipeline", "add_steps", "update_steps", "fix"]
    title: str
    status: Literal["pending", "applied", "partially_applied", "discarded"]
    steps: list[AssistantDraftStep]
    applied_step_ids: list[str] = Field(
        default_factory=list, description="steps the user accepted one by one (the rest are still drafts)"
    )
    problems: list[dict[str, Any]] = Field(
        description="{step_id, message, severity: Literal['error','warning']} ('Draft · 1 problem')"
    )
    rationale: str | None = Field(None, description="'I picked ResNet-18 because…'")


class AssistantProposalPatch(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {"status": "partially_applied", "applied_step_ids": ["clean_1", "resize_1"]}
    status: Literal["applied", "partially_applied", "discarded"]
    applied_step_ids: list[str] | None = Field(None)


AssistantContext.model_rebuild()
AssistantConversation.model_rebuild()
AssistantConversationInput.model_rebuild()
AssistantDraftStep.model_rebuild()
AssistantEvidence.model_rebuild()
AssistantMessage.model_rebuild()
AssistantMessageInput.model_rebuild()
AssistantProposal.model_rebuild()
AssistantProposalPatch.model_rebuild()

# The conversation of the Assistant design: a goal, the drafted pipeline (two steps accepted, one with a problem), a
# question about the red step and the proposed fix.
ASSISTANT_CONVERSATION_EXAMPLE: dict[str, Any] = {
    "id": "ac_91b2",
    "title": "retina-grading · new pipeline",
    "context_kind": "pipeline",
    "created_at": "2026-12-18T06:00:00Z",
    "updated_at": "2026-12-18T06:02:30Z",
    "messages": [
        {
            "id": "am_1",
            "role": "user",
            "text": "Classify retina images into 5 grades, I have 8k labelled images",
            "created_at": "2026-12-18T06:00:00Z",
            "proposals": [],
            "based_on": [],
            "suggestions": [],
        },
        {
            "id": "am_2",
            "role": "assistant",
            "text": "Here is a draft pipeline. Accept steps one by one or apply all from the banner.",
            "created_at": "2026-12-18T06:00:20Z",
            "proposals": [
                {
                    "id": "ap_1",
                    "kind": "draft_pipeline",
                    "title": "Retina grading pipeline",
                    "status": "partially_applied",
                    "steps": [
                        {
                            "id": "image_1",
                            "name": "Image folder",
                            "type": "dataset",
                            "summary": "var/data/fundus-2025",
                            "role": "source",
                            "config": {"dataset_id": "ds_fundus2025"},
                            "depends_on": [],
                            "action": "add",
                        },
                        {
                            "id": "clean_1",
                            "name": "Remove bad files",
                            "type": "preprocessing",
                            "summary": "corrupt · duplicates",
                            "role": "transform",
                            "config": {"drop_corrupt": True, "dedupe": True},
                            "depends_on": ["image_1"],
                            "action": "add",
                        },
                        {
                            "id": "resize_1",
                            "name": "Resize + augment",
                            "type": "preprocessing",
                            "summary": "224 × 224 · flip · RGB",
                            "role": "transform",
                            "config": {"image_size": 224, "hflip": True},
                            "depends_on": ["clean_1"],
                            "action": "add",
                        },
                        {
                            "id": "split_1",
                            "name": "Split",
                            "type": "preprocessing",
                            "summary": "stratified 80 / 10 / 10",
                            "role": "split",
                            "config": {"split": "stratified", "ratios": [0.8, 0.1, 0.1]},
                            "depends_on": ["resize_1"],
                            "action": "add",
                        },
                        {
                            "id": "finetune_1",
                            "name": "Fine-tune ResNet-18",
                            "type": "finetuning",
                            "summary": "ImageNet weights · 20 ep",
                            "role": "transform",
                            "config": {"model_name": "resnet18", "num_epochs": 20},
                            "depends_on": ["split_1"],
                            "action": "add",
                        },
                        {
                            "id": "evaluate_1",
                            "name": "Evaluate",
                            "type": "evaluation",
                            "summary": "test split · per class",
                            "role": "transform",
                            "config": {},
                            "depends_on": ["finetune_1"],
                            "action": "add",
                        },
                        {
                            "id": "quantize_1",
                            "name": "Int8 quantize",
                            "type": "optimization",
                            "summary": "dynamic · CPU",
                            "role": "transform",
                            "config": {"optimization_type": "quantization"},
                            "depends_on": ["evaluate_1"],
                            "action": "add",
                        },
                        {
                            "id": "deploy_1",
                            "name": "Deploy",
                            "type": "deployment",
                            "summary": "Docker model server",
                            "role": "output",
                            "config": {"deployment_target": "local"},
                            "depends_on": ["quantize_1"],
                            "action": "add",
                        },
                    ],
                    "applied_step_ids": ["image_1", "clean_1"],
                    "problems": [
                        {
                            "step_id": "finetune_1",
                            "message": "212 greyscale files; the model expects 3 channels",
                            "severity": "error",
                        }
                    ],
                    "rationale": "I picked ResNet-18 because 8k images is small for a ViT, and a "
                    "stratified split because the classes are uneven.",
                }
            ],
            "based_on": [
                {
                    "kind": "dataset",
                    "label": "fundus-2025 has 5 classes, imbalanced (Proliferative 3%)",
                    "dataset_id": "ds_fundus2025",
                    "files": None,
                }
            ],
            "suggestions": [],
        },
        {
            "id": "am_3",
            "role": "user",
            "text": "Why is the Fine-tune step red?",
            "created_at": "2026-12-18T06:02:00Z",
            "proposals": [],
            "based_on": [],
            "suggestions": [],
        },
        {
            "id": "am_4",
            "role": "assistant",
            "text": "The model expects 3-channel images, but 212 files in the dataset are greyscale (1 "
            "channel). Converting them to RGB in the Resize step fixes it.",
            "created_at": "2026-12-18T06:02:30Z",
            "proposals": [
                {
                    "id": "ap_2",
                    "kind": "fix",
                    "title": "Convert greyscale images to RGB",
                    "status": "pending",
                    "steps": [
                        {
                            "id": "resize_1",
                            "name": "Resize + augment",
                            "type": "preprocessing",
                            "summary": "224 × 224 · flip · RGB",
                            "role": "transform",
                            "config": {"image_size": 224, "hflip": True, "to_rgb": True},
                            "depends_on": ["clean_1"],
                            "action": "update",
                        }
                    ],
                    "applied_step_ids": [],
                    "problems": [],
                    "rationale": None,
                }
            ],
            "based_on": [
                {
                    "kind": "file_list",
                    "label": "212 greyscale files in fundus-2025",
                    "dataset_id": "ds_fundus2025",
                    "files": ["grade0/img_0012.png", "grade0/img_0187.png", "grade2/img_1043.png"],
                }
            ],
            "suggestions": ["Make it faster on CPU", "Add a sweep", "Explain this graph"],
        },
    ],
}
