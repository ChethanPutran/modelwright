"""Model Studio: the MGIR graph format, component library, validation, code generation and graph training."""

# Importing the package registers the component packs and the external nodes, so every lookup sees the full library.
from backend.core.engines.ml.backends import BACKENDS, Backend
from backend.core.engines.model_studio import (
    component_packs,
    component_packs_flow_pointcloud,
    component_packs_graph,
    component_packs_language,
    component_packs_modern,
    component_packs_tokens,
    estimators,
    external,
    library_nodes,
)

# The graph backend registers from above: core.ml cannot import this package.
if "torch-graph" not in BACKENDS:
    BACKENDS.register(
        "torch-graph",
        Backend(
            "torch-graph",
            "Model Studio graph (PyTorch)",
            modalities=("tabular", "image", "timeseries", "audio", "video", "image_text", "video_text", "graph"),
            tasks=(
                "classification",
                "regression",
                "forecasting",
                "gan",
                "vae",
                "diffusion",
                "flow_matching",
                "tokenizer",
                "token_autoregressive",
                "token_masked",
                "language_modeling",
                "masked_language_modeling",
            ),  # programs: ml/training/programs.py
            trainer="backend.core.engines.model_studio.trainer:train_graph",
        ),
    )

__all__ = [
    "component_packs",
    "component_packs_flow_pointcloud",
    "component_packs_graph",
    "component_packs_language",
    "component_packs_modern",
    "component_packs_tokens",
    "estimators",
    "external",
    "library_nodes",
]
