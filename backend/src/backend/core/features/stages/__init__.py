"""Stage handlers: the adapters between a pipeline node and the engines (core/engines/ml, data_collection, model_studio, ...).

One module per stage. The engine loads `build_node_handlers` by name (`engine/handlers/registry.py`); a stage
module may import the engine and any engine-layer package, which is why they live here and not inside those packages.
"""

from typing import Any

from backend.common.enums import NodeType
from backend.core.pipeline.engine.handlers.base_handler import BaseHandler


def build_node_handlers() -> dict[str, BaseHandler[Any]]:
    """Create one handler instance per pipeline node type."""
    from backend.core.features.stages.batch_inference import BatchInferenceHandler
    from backend.core.features.stages.data_collection import DataCollectionHandler
    from backend.core.features.stages.data_jobs import (
        DatasetImportHandler,
        LabelingSuggestionsHandler,
        LabelingVersionHandler,
        WaitForLabelsHandler,
    )
    from backend.core.features.stages.data_pipeline import DataPipelineHandler
    from backend.core.features.stages.dataset_publish import DatasetPublishHandler
    from backend.core.features.stages.deployment import DeploymentHandler
    from backend.core.features.stages.evaluation import EvaluationHandler
    from backend.core.features.stages.featurize import FeaturizeHandler
    from backend.core.features.stages.finetuning import FinetuningHandler
    from backend.core.features.stages.model_graph import ModelGraphHandler
    from backend.core.features.stages.optimization import OptimizationHandler
    from backend.core.features.stages.plugin_stage import PluginStageHandler
    from backend.core.features.stages.preprocessing import PreprocessingHandler
    from backend.core.features.stages.release import ReleaseHandler
    from backend.core.features.stages.tokenization import TokenizationHandler
    from backend.core.features.stages.training import TrainingHandler

    return {
        NodeType.DATA_INGESTION.value: DataCollectionHandler(),
        NodeType.DATA_PROCESSING.value: PreprocessingHandler(),
        NodeType.MODEL_TRAINING.value: TrainingHandler(),
        NodeType.MODEL_FINETUNING.value: FinetuningHandler(),
        NodeType.MODEL_EVALUATION.value: EvaluationHandler(),
        NodeType.OPTIMIZATION.value: OptimizationHandler(),
        NodeType.MODEL_DEPLOYMENT.value: DeploymentHandler(),
        NodeType.TOKENIZATION.value: TokenizationHandler(),
        NodeType.FEATURIZE.value: FeaturizeHandler(),
        NodeType.BATCH_INFERENCE.value: BatchInferenceHandler(),
        NodeType.MODEL_GRAPH.value: ModelGraphHandler(),
        NodeType.DATA_PIPELINE.value: DataPipelineHandler(),
        NodeType.RELEASE.value: ReleaseHandler(),
        NodeType.DATASET_PUBLISH.value: DatasetPublishHandler(),
        # Internal data jobs (ISS-0200): started from the data screens, not in the builder's catalog.
        NodeType.DATASET_IMPORT.value: DatasetImportHandler(),
        NodeType.LABELING_SUGGESTIONS.value: LabelingSuggestionsHandler(),
        NodeType.LABELING_DATASET_VERSION.value: LabelingVersionHandler(),
        NodeType.WAIT_FOR_LABELS.value: WaitForLabelsHandler(),
        NodeType.PLUGIN_STAGE.value: PluginStageHandler(),  # every stage a plugin adds (D27 §5)
    }
