"""Request and response models of model export formats and export requests."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract

ONNX_EXPORT_FIELDS: list[dict[str, Any]] = [
    {
        "name": "opset",
        "label": "Opset",
        "type": "select",
        "default": 17,
        "options": [{"value": 17, "label": "17"}, {"value": 18, "label": "18"}],
    },
    {
        "name": "dynamic_batch",
        "label": "Batch dimension (B)",
        "group": "Dynamic axes",
        "type": "boolean",
        "default": True,
    },
    {
        "name": "dynamic_image_size",
        "label": "Image size (H, W)",
        "group": "Dynamic axes",
        "type": "boolean",
        "default": False,
    },
    {
        "name": "verify",
        "label": "Compare outputs with PyTorch on 32 test images",
        "group": "Verify",
        "type": "boolean",
        "default": True,
    },
    {
        "name": "tolerance",
        "label": "Tolerance",
        "group": "Verify",
        "type": "number",
        "default": 0.0001,
        "display": "scientific",
        "depends_on": "verify",
    },
    {
        "name": "precision",
        "label": "Precision",
        "type": "select",
        "display": "segmented",
        "default": "float32",
        "options": [
            {"value": "float32", "label": "float32"},
            {"value": "float16", "label": "float16"},
            {"value": "int8", "label": "int8"},
        ],
    },
]


class ExportCheck(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "supported": True,
        "message": "every layer in this graph has an ONNX lowering.",
        "estimated_size_bytes": 46871347,
        "unsupported_components": [],
    }
    supported: bool
    message: str = Field(description="continues 'Supported: ' or 'Not supported: '")
    estimated_size_bytes: int | None = Field(None)
    unsupported_components: list[str] = Field(description="node ids without a lowering")


class ExportFormat(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "id": "onnx",
        "label": "ONNX",
        "status": "supported",
        "reason": None,
        "fields": [
            {
                "name": "opset",
                "type": "select",
                "default": 17,
                "options": [{"value": 17, "label": "17"}, {"value": 18, "label": "18"}],
            }
        ],
        "check": {
            "supported": True,
            "message": "every layer in this graph has an ONNX lowering.",
            "estimated_size_bytes": 46871347,
            "unsupported_components": [],
        },
    }
    id: Literal["onnx", "torchscript", "torch_export", "int8_state_dict", "huggingface", "tensorrt", "coreml", "edge"]
    label: str
    status: Literal["supported", "not_applicable", "coming_soon", "unsupported"]
    reason: str | None = Field(None, description="e.g. 'Not applicable to graph models'")
    plugin: str | None = Field(None, description="the first-party plugin to install first, e.g. 'onnx'")
    fields_: Any = Field(
        description=(
            "option schema in the same shape as the stage catalog fields, plus 'group' (a heading shared by several"
            " fields), 'depends_on' (a boolean field that enables this one) and 'display' ('segmented' for a select,"
            " 'scientific' for a number such as 1e-4)"
        ),
        alias="fields",
    )
    check: ExportCheck | None = Field(None, description="only for supported formats")
    default_artifact_name: str | None = Field(
        None, description="name the export is saved under in Artifacts, e.g. 'retina-classifier-v3.onnx'"
    )


def _export_format(fid: str, label: str, status: str, reason: str | None = None) -> dict[str, Any]:
    """An example ExportFormat without options (the formats listed under ONNX in the design)."""
    return {"id": fid, "label": label, "status": status, "reason": reason, "fields": [], "check": None}


class ExportFormatCatalog(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "model_kind": "graph",
        "parameters": 11200000,
        "input_spec": "image float32 [B, 3, 224, 224]",
        "formats": [
            {
                "id": "onnx",
                "label": "ONNX",
                "status": "supported",
                "reason": None,
                "fields": ONNX_EXPORT_FIELDS,
                "check": {
                    "supported": True,
                    "message": "every layer in this graph has an ONNX lowering.",
                    "estimated_size_bytes": 46871347,
                    "unsupported_components": [],
                },
                "default_artifact_name": "retina-classifier-v3.onnx",
            },
            _export_format("torchscript", "TorchScript", "supported"),
            _export_format("torch_export", "torch.export", "supported"),
            _export_format("int8_state_dict", "int8 state dict", "supported"),
            _export_format("huggingface", "Hugging Face format", "not_applicable", "Not applicable to graph models"),
            _export_format("tensorrt", "TensorRT", "coming_soon"),
            _export_format("coreml", "Core ML", "coming_soon"),
            _export_format("edge", "Edge targets", "coming_soon"),
        ],
        "default_format": "onnx",
    }
    model_kind: Literal["graph", "language_model"]
    parameters: int | None = Field(None, description="None when the weights file does not say")
    input_spec: str | None = Field(None, description="e.g. 'image float32 [B, 3, 224, 224]'")
    formats: list[ExportFormat]
    default_format: str


class ExportRequest(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "format": "onnx",
        "options": {},
        "artifact_name": "retina-classifier-v3.onnx",
    }
    format: str = Field(description="ExportFormat.id with status 'supported'")
    options: dict[str, Any] = Field(
        default_factory=dict, description="values for the format's fields, validated by the backend config model"
    )
    artifact_name: str | None = Field(None, description="default '<model>-v<version>.<ext>'")
