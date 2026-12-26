"""Request and response models of the model import routes (d21 "ImportModel", ISS-0109)."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract

SANDBOX_NOTE = (
    "The model is built on the meta device: no weights are loaded and nothing is computed. Models that need their "
    "own code (trust_remote_code) are refused; that code is never run on this server."
)


class ImportSource(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "huggingface",
        "label": "Hugging Face",
        "input": "model_id",
        "placeholder": "google/vit-base-patch16-224",
        "enabled": True,
        "disabled_reason": None,
        "supports_remote_code": True,
        "sandbox_note": SANDBOX_NOTE,
    }
    id: Literal["torchvision", "timm", "huggingface", "python_file"]
    label: str
    input: Literal["model_id", "file"]
    placeholder: str | None = Field(None)
    enabled: bool
    disabled_reason: str | None = Field(None)
    supports_remote_code: bool
    sandbox_note: str | None = Field(None, description="how the import is isolated, shown under the form")


class ImportAnalyseRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "source": "huggingface",
        "model_id": "google/vit-base-patch16-224",
        "file_id": None,
        "trust_remote_code": False,
        "target_graph_id": "mg_retina_resnet18",
    }
    source: str = Field(description="ImportSource.id")
    model_id: str | None = Field(None)
    file_id: str | None = Field(None, description="for python_file (multipart upload)")
    trust_remote_code: bool = Field(description="(default false)")
    target_graph_id: str | None = Field(None, description="graph whose head and dataset decide the head replacement")


class ImportedNode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "vit_layernorm",
        "label": "LayerNorm",
        "backing": "component",
        "note": "",
    }
    id: str
    label: str
    backing: Literal["component", "library", "not_trainable"]
    note: str = Field(description="why, for a node that is not an ordinary component")


class ImportAnalysis(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "analysis_id": "ia_5f0c2a9d81b34e6aa1c07d2e",
        "model_class": "ViTForImageClassification",
        "note": "config read on the meta device, no weights downloaded yet",
        "graph_nodes": 224,
        "structure_note": "12 encoder blocks",
        "weights_bindable": 198,
        "weights_total": 200,
        "parameters": 86600000,
        "training_bytes_estimate": 3328599654,
        "visual_nodes": 211,
        "opaque_nodes": 0,
        "library_nodes": 13,
        "opaque_note": (
            "Every part maps to a component or a library module: everything trains. 13 part(s) are library modules "
            "(rebuilt from their class: they train and their weights bind, but their inside is not shown)."
        ),
        "nodes": [
            {"id": "vit_layernorm", "label": "LayerNorm", "backing": "component", "note": ""},
            {
                "id": "vit_pooler",
                "label": "Library: ViTPooler",
                "backing": "library",
                "note": "Library module transformers.models.vit.modeling_vit.ViTPooler: it trains, but its inside is not "
                "shown.",
            },
        ],
        "unbound_weights": ["classifier.weight", "classifier.bias"],
        "head_replacement": "The 1000-class head is replaced by a 5-class head for retina grading.",
        "requires_remote_code": False,
    }
    analysis_id: str = Field(description="pass to POST /imports")
    model_class: str
    note: str = Field(description="how it was analysed")
    graph_nodes: int
    structure_note: str = Field(description="e.g. '12 encoder blocks'")
    weights_bindable: int
    weights_total: int
    parameters: int
    training_bytes_estimate: int | None = Field(None)
    visual_nodes: int
    opaque_nodes: int = Field(description="external nodes: shown, but not trainable")
    library_nodes: int = Field(0, description="library modules rebuilt from their class: trainable, inside not shown")
    opaque_note: str = Field(description="plain text; `backticks` mark code")
    nodes: list[ImportedNode] = Field(default_factory=list, description="every node of the graph and what will train")
    unbound_weights: list[str]
    head_replacement: str | None = Field(None)
    requires_remote_code: bool


class ImportRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "analysis_id": "ia_5f0c2a9d81b34e6aa1c07d2e",
        "trust_remote_code": False,
        "target_graph_id": None,
        "name": "retina-vit-base",
    }
    analysis_id: str
    trust_remote_code: bool
    target_graph_id: str | None = Field(
        None, description="import as a new revision of this graph; null creates a new graph"
    )
    name: str | None = Field(None)


ImportSource.model_rebuild()
ImportAnalyseRequest.model_rebuild()
ImportAnalysis.model_rebuild()
ImportRequest.model_rebuild()

# The import sources as the ImportModel design shows them.
IMPORT_SOURCES_EXAMPLE: list[dict[str, Any]] = [
    {
        "id": "torchvision",
        "label": "torchvision",
        "input": "model_id",
        "placeholder": "resnet18",
        "enabled": True,
        "disabled_reason": None,
        "supports_remote_code": False,
        "sandbox_note": SANDBOX_NOTE,
    },
    {
        "id": "timm",
        "label": "timm",
        "input": "model_id",
        "placeholder": "vit_tiny_patch16_224",
        "enabled": True,
        "disabled_reason": None,
        "supports_remote_code": False,
        "sandbox_note": SANDBOX_NOTE,
    },
    ImportSource.EXAMPLE,
    {
        "id": "python_file",
        "label": "Python file",
        "input": "file",
        "placeholder": None,
        "enabled": False,
        "disabled_reason": (
            "Importing a Python file means running its code, which needs the sandboxed runner (ISS-0122); it is not "
            "available yet"
        ),
        "supports_remote_code": True,
        "sandbox_note": SANDBOX_NOTE,
    },
]
