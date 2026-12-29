"""The plugin's entry point (group ``modelwright.plugins``): the vLLM serving runtime."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_serving_pro.vllm import VLLM


def register(context: PluginContext) -> None:
    context.register_serving_runtime(VLLM)
