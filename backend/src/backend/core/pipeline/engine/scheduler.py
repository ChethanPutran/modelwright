"""Scheduling of ready pipeline nodes: ordering strategies and memory-aware admission."""

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from backend.common.enums import NodeStatus
from backend.core.engines.runs.models import Pipeline, PipelineNode, ResourceAvailability, SchedulingContext

from .base import SchedulingStrategy


class FIFOScheduler(SchedulingStrategy):
    """First In First Out scheduler"""
    
    def schedule(self, pipeline: Pipeline, ready_nodes: list[str]) -> list[str]:
        return ready_nodes  # Preserve order

class PriorityScheduler(SchedulingStrategy):
    """Priority-based scheduler"""
    
    def __init__(self, priority_func: Callable[[PipelineNode], int] | None = None) -> None:
        self.priority_func = priority_func or self._default_priority
    
    def _default_priority(self, node: PipelineNode) -> int:
        priority_map = {
            "model_training": 1,
            "data_processing": 2,
            "data_ingestion": 3,
            "model_evaluation": 4,
            "model_deployment": 5,
            "batch_inference": 5,
            "model_graph": 1,
            "data_pipeline": 2,
            "release": 5,
            "dataset_publish": 5,
            "labeling_dataset_version": 2,
            "dataset_import": 3,
            "labeling_suggestions": 4,
        }
        return priority_map.get(node.type.value, 10)
    
    def schedule(self, pipeline: Pipeline, ready_nodes: list[str]) -> list[str]:
        nodes_with_priority = [
            (node_id, self.priority_func(pipeline.nodes[node_id]))
            for node_id in ready_nodes
        ]
        nodes_with_priority.sort(key=lambda x: x[1])
        return [node_id for node_id, _ in nodes_with_priority]

# Default free memory (GB) a node needs before it starts, when its config
# does not set `memory_gb`. Network-bound stages need little.
DEFAULT_MEMORY_GB = {
    "data_ingestion": 0.5,
    "data_processing": 1.0,
    "tokenization": 1.0,
    "featurize": 1.0,
    "model_training": 1.5,
    "model_finetuning": 2.0,
    "model_evaluation": 1.0,
    "optimization": 1.5,
    "model_deployment": 0.5,
    "batch_inference": 1.0,
    "model_graph": 0.25,
    "data_pipeline": 1.0,
    "release": 0.25,
    "dataset_publish": 0.25,
    "dataset_import": 0.5,  # streams files to disk; images are written one at a time
    "labeling_suggestions": 1.0,  # a small Model Studio classifier scoring batches of 64 items
    "labeling_dataset_version": 0.5,  # copies files or rewrites one table
    "wait_for_labels": 0.0,  # waits in the API process for people; takes nothing from the machine
    "plugin_stage": 1.0,  # a stage a plugin adds; a step's compute settings can ask for more
}
FALLBACK_MEMORY_GB = 2.0


# Step types that only wait, for people: no worker, worker slot, memory reservation or quota.
WAITING_STEPS = frozenset({"wait_for_labels"})

ESTIMATE_KEY = "resource_estimate"


def node_requirements(node: PipelineNode, pipeline: Pipeline | None = None) -> tuple[float, float]:
    """(cpu, memory_gb) a node needs free before it can start.

    An explicit ``memory_gb`` resource wins; otherwise the larger of the stage default and an estimate from the
    node's model and batch (``resource_estimate.py``, ISS-0005), worked out once and kept in the node's metadata.
    With ``pipeline``, a model wired from an upstream step (already finished when the node is ready) is used too.
    """
    resources = node.config.resources or {}
    node_type = str(getattr(node.type, "value", node.type))
    if node_type in WAITING_STEPS:
        return 0.0, 0.0
    cpu = resources.get("cpu", 1)
    if "memory_gb" in resources:
        return float(cpu), float(resources["memory_gb"])
    default = DEFAULT_MEMORY_GB.get(node_type, FALLBACK_MEMORY_GB)
    return float(cpu), max(float(default), float(memory_estimate(node, pipeline).get("memory_gb") or 0))


def upstream_model(node: PipelineNode, pipeline: Pipeline | None) -> str | None:
    """The model output of the nearest finished upstream step, the one the resolver would wire into ``node``."""
    from .artifact_resolver import _ancestors_nearest_first, _output_of

    if pipeline is None:
        return None
    for ancestor in _ancestors_nearest_first(pipeline, node.id):
        found = _output_of(pipeline.nodes[ancestor], "model")
        if found:
            return found
    return None


def memory_estimate(node: PipelineNode, pipeline: Pipeline | None = None) -> dict[str, Any]:
    """The cached estimate for ``node`` ({} when its model is not known before it runs)."""
    from .resource_estimate import estimate_memory

    if ESTIMATE_KEY not in node.metadata:
        found = estimate_memory(node, upstream_model(node, pipeline))
        node.metadata[ESTIMATE_KEY] = {"memory_gb": found.memory_gb, "basis": found.basis} if found else {}
    cached: dict[str, Any] = node.metadata[ESTIMATE_KEY]
    return cached


class PipelineScheduler:
    """Main scheduler orchestrating pipeline execution"""
    
    def __init__(self, strategy: SchedulingStrategy | None = None) -> None:
        self.strategy = strategy or FIFOScheduler()
        self._dependency_counter: dict[str, int] = defaultdict(int)
        self._reverse_dependencies: dict[str, list[str]] = defaultdict(list)
    
    def get_ready_nodes(self, pipeline: Pipeline, context: SchedulingContext) -> list[str]:
        """Determine which nodes are ready to execute"""
        ready_nodes = []
        
        for node_id, node in pipeline.nodes.items():
            # Skip nodes that are already completed, running, or failed
            if node.status in [NodeStatus.COMPLETED, NodeStatus.RUNNING, NodeStatus.FAILED,
                               NodeStatus.CANCELLED, NodeStatus.SKIPPED]:
                continue
            
            # Check all dependencies are completed
            dependencies = pipeline.get_dependencies(node_id)
            all_deps_completed = all(
                pipeline.nodes[dep].status == NodeStatus.COMPLETED
                for dep in dependencies
            )
            
            if all_deps_completed:
                ready_nodes.append(node_id)
        
        return ready_nodes
    
    def schedule_pipeline(self, pipeline: Pipeline, context: SchedulingContext) -> list[str]:
        """
        Schedule the pipeline execution
        Returns: List of node IDs to execute in order
        """
        ready_nodes = self.get_ready_nodes(pipeline, context)
        
        if not ready_nodes:
            return []
        
        # Apply scheduling strategy
        scheduled_nodes = self.strategy.schedule(pipeline, ready_nodes)
        
        # Apply resource constraints
        scheduled_nodes = self._apply_resource_constraints(
            scheduled_nodes, 
            pipeline, 
            context.resource_availability
        )
        
        return scheduled_nodes
    
    def _apply_resource_constraints(
        self, 
        nodes: list[str], 
        pipeline: Pipeline,
        resource_availability: ResourceAvailability
    ) -> list[str]:
        """Filter nodes that can be executed based on resource availability"""
        available_nodes = []
        
        for node_id in nodes:
            node = pipeline.nodes[node_id]
            required_cpu, required_memory = node_requirements(node, pipeline)
            
            if (resource_availability.cpu >= required_cpu and
                resource_availability.memory >= required_memory):
                available_nodes.append(node_id)
        
        return available_nodes