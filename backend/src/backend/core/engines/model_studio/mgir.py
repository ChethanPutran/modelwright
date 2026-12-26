"""MGIR v0: the stored model-graph document (see docs/design/d09-graph-ir.md §4-5).

Slice 1 supports one top-level definition per submodel whose nodes are library components. The schema already carries
the fields later slices need (several definitions, ``enabled_if``, ``shares``), so documents stay forward compatible.
"""

from __future__ import annotations

import hashlib
import json
import keyword
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from backend.core.engines.model_studio.config import MGIR_VERSION

# Where a graph comes from: ``x-paper`` on the package (the paper a reader built it from) and ``x-source`` on a node (the
# page and quote that state it). Kept with the document like every ``x-*`` key, but a citation does not change the model,
# so neither is part of the content hash. Other ``x-*`` keys stay in it: ``x-external``, for one, holds a node's code.
PAPER_KEY = "x-paper"
SOURCE_KEY = "x-source"

ParamValue = int | float | bool | str | list[Any] | dict[str, Any] | None

# Names that would shadow nn.Module members or Python names in generated code.
RESERVED_IDS = frozenset(
    {
        "self",
        "torch",
        "nn",
        "F",
        "math",
        "training",
        "forward",
        "parameters",
        "modules",
        "children",
        "buffers",
        "state_dict",
        "to",
        "cuda",
        "cpu",
        "eval",
        "train",
        "apply",
        "half",
        "float",
        "double",
        "type",
        "zero_grad",
        "register_buffer",
        "register_module",
        "build_model",
    }
)
IDENTIFIER_PATTERN = r"^[a-z_][a-z0-9_]{0,63}$"


def check_identifier(value: str) -> str:
    """Reject Python keywords and names that collide with nn.Module attributes."""
    if keyword.iskeyword(value) or value in RESERVED_IDS:
        raise ValueError(f"'{value}' is a reserved name; choose another id")
    return value


Identifier = Annotated[str, Field(pattern=IDENTIFIER_PATTERN), AfterValidator(check_identifier)]


class TensorTypeSpec(BaseModel):
    """Declared type of a graph input: dtype plus a shape of ints and symbol names."""

    dtype: str = "float32"
    shape: list[int | str] = Field(default_factory=list)


class PortDecl(BaseModel):
    name: Identifier
    type: TensorTypeSpec | None = None
    doc: str = ""
    label: str = Field(default="", max_length=60, description="Display name on the canvas, e.g. 'Image input'")
    note: str = Field(default="", max_length=80, description="Short caption on the canvas in place of the type")


class Node(BaseModel):
    model_config = ConfigDict(extra="allow")  # keeps x-* annotations from plugins

    id: Identifier
    uid: str = ""
    op: str
    params: dict[str, ParamValue] = Field(default_factory=dict)
    enabled_if: str | None = None
    shares: str | None = None
    label: str = Field(default="", max_length=60, description="Display name on the canvas, e.g. 'Classifier head'")
    note: str = Field(
        default="", max_length=80, description="Short caption shown in place of the parameter summary, e.g. 'CLS → 5'"
    )


class Edge(BaseModel):
    src: str
    dst: str


class SymbolDecl(BaseModel):
    kind: str = "dim"
    min: int = 1
    max: int | None = None
    example: int | None = None


class Definition(BaseModel):
    doc: str = ""
    params: list[dict[str, Any]] = Field(default_factory=list)
    inputs: list[PortDecl]
    outputs: list[PortDecl]
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


class Submodel(BaseModel):
    definition: str
    args: dict[str, ParamValue] = Field(default_factory=dict)


class ModelPackage(BaseModel):
    model_config = ConfigDict(extra="allow")

    mgir_version: str = MGIR_VERSION
    kind: Literal["model_package"] = "model_package"
    id: str = ""
    name: str = Field(default="model", min_length=1, max_length=100)
    imports: dict[str, str] = Field(default_factory=lambda: {"core": f"mgir-core@{MGIR_VERSION}"})
    symbols: dict[str, SymbolDecl] = Field(default_factory=dict)
    definitions: dict[str, Definition]
    submodels: dict[str, Submodel]
    layout: dict[str, Any] = Field(default_factory=dict)

    def main_definition(self) -> tuple[str, Definition]:
        """The definition built by the ``model`` submodel (or the only submodel)."""
        sub = self.submodels.get("model") or next(iter(self.submodels.values()), None)
        if sub is None:
            raise ValueError("The package has no submodels; add one named 'model'")
        if sub.definition not in self.definitions:
            raise ValueError(f"Submodel refers to an unknown definition '{sub.definition}'")
        return sub.definition, self.definitions[sub.definition]


def content_hash(package: ModelPackage) -> str:
    """sha256 of the canonical semantic content (layout, docs, display labels, provenance and the id excluded), d09 §5.1."""
    data = package.model_dump(mode="json")
    for key in ("layout", "id", PAPER_KEY):
        data.pop(key, None)
    for definition in data.get("definitions", {}).values():
        definition.pop("doc", None)
        for item in [*definition.get("inputs", []), *definition.get("outputs", []), *definition.get("nodes", [])]:
            item.pop("label", None)
            item.pop("note", None)
            item.pop(SOURCE_KEY, None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
