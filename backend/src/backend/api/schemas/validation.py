"""The validation report as the editor reads it (d21 "Validation"); the code sync returns it."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from backend.api.schemas.base import Contract


class DiagnosticFix(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "label": "Use bf16",
        "safe": False,
        "op": {"type": "set_target", "field": "precision", "value": "bf16"},
    }
    label: str = Field(description="button text")
    safe: bool = Field(description="NEW, included in 'Fix All Safe'")
    op: dict[str, Any] = Field(
        description="{type: Literal['set_param','insert_before','set_input_dtype','connect','set_target','set_symbol_example'], node?, param?, value?, port?, op?, params?, src?, dst?, field?, symbol?}"
    )


class Diagnostic(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "code": "E-SHAPE-002",
        "message": "Linear in_features 512 does not match its input 768",
        "severity": "error",
        "node": "lin",
        "port": "x",
        "param": "in_features",
        "edge": 3,
        "detail": "CLS pool outputs 768 features per image, so this layer cannot accept it.",
        "expected": "float32 [B, 512]",
        "actual": "float32 [B, 768]",
        "fixes": [
            {
                "label": "Set in_features = 768",
                "safe": True,
                "op": {"type": "set_param", "node": "lin", "param": "in_features", "value": 768},
            }
        ],
    }
    code: str = Field(description="d09 §11.2 code, e.g. E-SHAPE-002")
    message: str = Field(description="one-line title")
    severity: Literal["error", "warning", "info"]
    node: str | None = Field(None)
    port: str | None = Field(None)
    param: str | None = Field(None)
    edge: int | None = Field(None, description="index into edges")
    fixes: list[DiagnosticFix] | None = Field(None)
    detail: str | None = Field(None, description="NEW, why it is a problem")
    expected: str | None = Field(None, description="NEW, expected type text, e.g. '[B, 512]'")
    actual: str | None = Field(None, description="NEW, actual type text, e.g. '[B, 768]'")


class DryRunResult(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "ok": True,
        "device": "meta",
        "outputs": {"logits": [64, 5]},
        "mismatches": [],
        "seconds": 0.041,
    }
    ok: bool
    device: Literal["meta", "cpu"] | None = Field(None)
    outputs: dict[str, list[int]] | None = Field(None)
    mismatches: list[dict[str, Any]] | None = Field(None, description="{output, static, actual}")
    error: str | None = Field(None)
    seconds: float


class GraphTargetReport(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "backend": "torch",
        "device": "auto",
        "precision": "fp32",
        "memory_fraction": 0.9,
        "resolved_device": "cuda",
        "device_memory_bytes": 25769803776,
        "training_bytes_estimate": 3330000000,
    }
    backend: Literal["torch", "onnx", "torch_int8"]
    device: Literal["auto", "cpu", "cuda"]
    precision: Literal["fp32", "bf16", "fp16"]
    memory_fraction: float
    resolved_device: Literal["cpu", "cuda"]
    device_memory_bytes: int
    training_bytes_estimate: int | None = Field(None, description="scaled for precision")


class ValidationEdge(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "index": 3,
        "src": "conv1:out",
        "dst": "bn1:x",
        "type": "float32 [B, 32, 112, 112]",
    }
    index: int = Field(description="edge position in the definition")
    src: str = Field(description="node:port")
    dst: str = Field(description="node:port")
    type_: str | None = Field(None, description="tensor type text shown on the edge", alias="type")


class ValidationNode(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "component": "pkg.ResBlock",
        "label": "ResBlock",
        "params": 1520000,
        "outputs": {"out": "float32 [B, 256, 14, 14]"},
        "resolved_params": {"in_channels": 32, "out_channels": 256, "repeat": 4},
        "inputs": {"x": "float32 [B, 32, 112, 112]"},
        "activation_bytes": 41000000,
        "backing": "component",
        "backing_note": "",
    }
    component: str = Field(description="component ref, e.g. core.nn.Conv2d@1")
    label: str
    params: int | None = Field(None, description="parameter count")
    outputs: dict[str, str] = Field(description="output port -> type text")
    resolved_params: dict[str, Any] | None = Field(None)
    definition: str | None = Field(None, description="set for nodes inside a subgraph instance")
    inputs: dict[str, str] = Field(description="NEW: input port -> type text")
    activation_bytes: int | None = Field(
        None, description="NEW: fp32 bytes of this node's outputs at the example symbol values"
    )
    backing: Literal["component", "library", "not_trainable"] = Field(
        "component", description="what computes the node; a not_trainable node stops a run"
    )
    backing_note: str = Field("", description="why, for a node that is not an ordinary component")


class ValidationSummary(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "parameters": 1840000,
        "weights_bytes": 7360000,
        "activation_bytes": 43000000,
        "training_bytes_estimate": 3330000000,
        "batch_example": 64,
        "note": "Estimate: ...",
    }
    parameters: int
    weights_bytes: int
    activation_bytes: int | None = Field(None)
    training_bytes_estimate: int | None = Field(None, description="fp32 weights+grads+AdamW+2x activations")
    batch_example: int | None = Field(None)
    note: str


class ValidationReport(Contract):
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "valid": True,
        "content_hash": "sha256:9c1e...",
        "definition": "Model",
        "diagnostics": [],
        "counts": {"errors": 0, "warnings": 1},
        "nodes": {},
        "edges": [],
        "inputs": {"image": "float32 [B, 3, 224, 224]"},
        "outputs": {"logits": "float32 [B, 5]"},
        "symbols": {"B": 64},
        "summary": {
            "parameters": 1840000,
            "weights_bytes": 7360000,
            "activation_bytes": 43000000,
            "training_bytes_estimate": 3330000000,
            "batch_example": 64,
            "note": "Estimate: ...",
        },
    }
    valid: bool = Field(description="no error diagnostics")
    content_hash: str
    definition: str = Field(description="definition analysed")
    diagnostics: list[Diagnostic]
    counts: dict[str, int] = Field(description="errors, warnings (info added by the Validation extension)")
    nodes: dict[str, ValidationNode]
    edges: list[ValidationEdge]
    inputs: dict[str, str] = Field(description="graph input port -> type text")
    outputs: dict[str, str] = Field(description="graph output port -> type text")
    symbols: dict[str, int] = Field(description="example values per symbol")
    summary: ValidationSummary
    target: GraphTargetReport | None = Field(None, description="only when the main definition is validated")
    dry_run: DryRunResult | None = Field(None, description="when dry_run=true and the graph is valid")


DiagnosticFix.model_rebuild()
Diagnostic.model_rebuild()
DryRunResult.model_rebuild()
GraphTargetReport.model_rebuild()
ValidationEdge.model_rebuild()
ValidationNode.model_rebuild()
ValidationSummary.model_rebuild()
ValidationReport.model_rebuild()
