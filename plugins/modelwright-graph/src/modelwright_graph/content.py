"""The plugin's templates and samples, under the ids they had in the core (D27 §7)."""

from __future__ import annotations

from backend.core.features.samples.catalog import Sample
from backend.core.pipeline.engine.template_defs import TemplateDef, TemplateInputDef
from backend.core.pipeline.engine.templates_library import _step
from modelwright_graph import data_networks

MODALITY_LABELS = {"graph": "Graphs"}

PIPELINE_TEMPLATES = [
    TemplateDef(
        id="graph_classifier",
        name="Graph classifier",
        summary="Tell networks apart by their structure.",
        description=(
            "Describe each graph by its size, degrees and triangles, and train a small network on those numbers."
        ),
        modality="graph",
        tags=["model studio", "classification", "graphs"],
        chips=["Graphs", "Describe", "Train", "Eval"],
        source="Folder of graphs",
        steps=[
            _step("describe", "featurize", "Describe each graph", "prep", modality="graph"),
            _step("graph", "model_graph", "MLP graph", "model"),
            _step("train", "training", "Train", "train", model_type="graph", graph_task="classification"),
            _step("evaluate", "evaluation", "Evaluate", "eval"),
        ],
        inputs=[
            TemplateInputDef(step="describe", field="dataset_path", help="One sub-folder of graph files per class."),
            TemplateInputDef(step="graph", field="model_graph", help="A graph saved in Model Studio (MLP classifier)."),
        ],
        provide="A folder with one sub-folder of graph files (nodes and edges) per class.",
        estimate="About a minute on the CPU",
    ),
]

SAMPLES = [
    Sample(
        id="networks",
        title="Rings, trees and communities",
        modality="graph",
        modality_label="Graphs",
        description="Tell three kinds of network apart by their size, links and triangles.",
        data_summary=f"{len(data_networks.NETWORKS) * data_networks.GRAPHS_PER_CLASS} generated graphs",
        estimate="under a minute on CPU",
        pipeline_template_id="graph_classifier",
        generate=data_networks.networks_zip,
        settings={
            "featurize": {"dataset_path": "{dataset}"},
            "model_graph": {"model_graph": "{graph}"},
            "training": {"model_graph": "{graph}", "num_epochs": 30, "max_steps": 0},
        },
        graph_template="mlp_classifier",
        num_classes=len(data_networks.NETWORKS),
        size_on_features=True,
    ),
]
