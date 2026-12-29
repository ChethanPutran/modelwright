"""The plugin's entry point (group ``modelwright.plugins``): the managed deployment targets and the GPU rental providers,
under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_cloud.azure_ml import AzureMlTarget
from modelwright_cloud.huggingface import HuggingFaceTarget
from modelwright_cloud.lambda_cloud import LambdaCloudTarget
from modelwright_cloud.runpod import RunPodTarget
from modelwright_cloud.sagemaker import SageMakerTarget
from modelwright_cloud.vertex_ai import VertexAiTarget


def register(context: PluginContext) -> None:
    for target in (SageMakerTarget, AzureMlTarget, VertexAiTarget, HuggingFaceTarget):
        context.register_cloud_target(target)
    for provider in (LambdaCloudTarget, RunPodTarget):
        context.register_compute_provider(provider)
