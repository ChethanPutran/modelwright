"""The plugin's entry point (group ``modelwright.plugins``): the Ray execution backend and the Kubernetes runtime, under
the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_distributed.kubernetes import KubernetesLauncher
from modelwright_distributed.ray_backend import RAY


def register(context: PluginContext) -> None:
    context.register_execution_backend(RAY)
    context.register_compute_runtime(KubernetesLauncher)
