"""Pydantic models of the pipeline graph: nodes, edges, the pipeline, scheduling context and UI layout."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

from backend.common.enums import NodeStatus, NodeType


class NodeConfig(BaseModel):
    """Configuration for a pipeline node"""
    parameters: dict[str, Any] = Field(default_factory=dict, description="Parameters for the node execution")
    resources: dict[str, Any] = Field(default_factory=lambda: {"cpu": 1, "memory": "2Gi"}, description="Resources required for the node execution")
    retry_policy: dict[str, Any] = Field(default_factory=lambda: {"max_retries": 3, "delay": 5}, description="Retry policy for the node execution")

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")

class PipelineNode(BaseModel):
    """Represents a node in the pipeline DAG"""
    id: str = Field(default_factory=lambda: str(uuid4()), description="Unique identifier for the node")
    name: str = Field(default="Unnamed Node", description="Human-readable name for the node")
    type: NodeType  = Field(description="Type of the node (e.g., data_ingestion, model_training)")
    config: NodeConfig = Field(default_factory=NodeConfig, description="Configuration for the node")
    status: NodeStatus = Field(default=NodeStatus.PENDING, description="Current status of the node")
    start_time: datetime | None = Field(default=None, description="Start time of the node execution")
    end_time: datetime | None = Field(default=None, description="End time of the node execution")
    error: str | None = Field(default=None, description="Error message if the node failed")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata for the node")
    job: Any | None = Field(default=None, description="Reference to the job associated with this node, if any")

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")
  

class PipelineEdge(BaseModel):
    """Represents a dependency between nodes"""
    source: str = Field(description="ID of the source node")
    target: str = Field(description="ID of the target node")
    condition: str | None = Field(default=None, description="Condition for this edge to be followed (e.g., 'on_success', 'on_failure')")

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")
    
class Carry(BaseModel):
    """An output of one round that is an input of the next (D29 §11)."""

    source: str = Field(description="Step of the group whose output is carried")
    kind: str = Field(description="What is carried, such as model or dataset")
    target: str = Field(description="Step of the group that takes it in the next round")
    field: str | None = Field(default=None, description="The setting that takes it, when several could")


class BestRound(BaseModel):
    """The value that compares rounds: the step gives the outputs of the best one."""

    value: str = Field(description="<step>.<output>, such as evaluate.metrics.accuracy")
    mode: Literal["max", "min"] = "max"
    patience: int | None = Field(default=None, ge=1, description="Stop after this many rounds without a better value")


class Repeat(BaseModel):
    """A group of steps that runs in rounds and is one step to the rest of the pipeline (D29 §11)."""

    id: str
    name: str = "Repeat"
    steps: list[str] = Field(min_length=1)
    until: str = Field(description="A condition written as run_if is, checked after each round")
    max_rounds: int = Field(ge=1, le=100)
    carry: list[Carry] = Field(default_factory=list)
    best: BestRound | None = None
    fail_when_unmet: bool = False


class Pipeline(BaseModel):
    """Main pipeline model"""
    id: UUID = Field(default_factory=uuid4)
    name: str = Field(default="Unnamed Pipeline")
    description: str | None = Field(default=None)
    nodes: dict[str, PipelineNode] = Field(default_factory=dict)
    edges: list[PipelineEdge] = Field(default_factory=list)
    version: int = 1
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    tags: list[str] = Field(default_factory=list)
    repeats: list[Repeat] = Field(default_factory=list)
    
    def add_node(self, node: PipelineNode) -> None:
        self.nodes[node.id] = node
    
    def add_edge(self, edge: PipelineEdge) -> None:
        self.edges.append(edge)
    
    def get_dependencies(self, node_id: str) -> list[str]:
        """Get all dependencies for a node"""
        return [edge.source for edge in self.edges if edge.target == node_id]
    
    def get_dependents(self, node_id: str) -> list[str]:
        """Get all nodes that depend on this node"""
        return [edge.target for edge in self.edges if edge.source == node_id]
    
    @staticmethod
    def from_dict( data: dict[str, Any]) -> 'Pipeline':
        """Create a Pipeline instance from a dictionary"""
        nodes = {node_data['id']: PipelineNode(**node_data) for node_data in data.get('nodes', [])}
        edges = [PipelineEdge(**edge_data) for edge_data in data.get('edges', [])]
        return Pipeline(
            id=data.get('id', uuid4()),
            name=data.get('name', "Unnamed Pipeline"),
            description=data.get('description'),
            nodes=nodes,
            edges=edges,
            version=data.get('version', 1),
            created_at=data.get('created_at', datetime.now()),
            updated_at=data.get('updated_at', datetime.now()),
            tags=data.get('tags', []),
            repeats=data.get('repeats') or [],
        )

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")

class ResourceAvailability(BaseModel):
    """
    Free resources on the host right now.

    All fields are float. Memory is in GB and may include a fractional part
    (e.g. 1.83 GB free), so it must NOT be int.
    """
    cpu: float = 0.0
    memory: float = 0.0
    gpu: float = 0.0
    disk: float = 0.0

    @field_validator("cpu", "memory", "gpu", "disk", mode="before")
    @classmethod
    def _coerce_to_float(cls, v: Any) -> float:
        if v is None:
            return 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0


class SchedulingContext(BaseModel):
    """Context object for scheduling decisions"""
    pipeline: Pipeline = Field(description="The pipeline being scheduled")
    completed_nodes: list[str] = Field(default_factory=list)
    failed_nodes: list[str] = Field(default_factory=list)
    running_nodes: list[str] = Field(default_factory=list)
    # Changed from Dict[str, ResourceAvailability] to a single object.
    # The executor was passing {"cpu": 4, "memory": 16} which Pydantic
    # was trying to interpret as {key -> ResourceAvailability}; that
    # produced "resource_availability.memory" validation errors.
    resource_availability: ResourceAvailability = Field(
        default_factory=ResourceAvailability,
        description="Current resource availability in the system",
    )
    node_results: dict[str, Any] = Field(default_factory=dict)
    execution_history: list[dict[str, Any]] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

class NodePosition(BaseModel):
    """Position of a node in the UI graph"""
    x: float = Field(default=0.0)
    y: float = Field(default=0.0)

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")
    
class VisualNode(BaseModel):
    """Node with visual properties for UI rendering"""
    node: PipelineNode
    position: NodePosition = Field(default_factory=NodePosition)
    style: dict[str, Any] = Field(default_factory=dict)
    selected: bool = Field(default=False)
    collapsed: bool = Field(default=False)

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")
    
class VisualEdge(BaseModel):
    """Edge with visual properties for UI rendering"""
    edge: PipelineEdge
    style: dict[str, Any] = Field(default_factory=dict)
    label: str | None = Field(default=None)

    def to_dict(self) -> dict[str, Any]:
        """Pydantic v1-style alias kept for legacy callers."""
        return self.model_dump(mode="json")