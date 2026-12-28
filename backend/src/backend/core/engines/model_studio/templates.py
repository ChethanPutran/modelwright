"""Starter graphs for the template gallery (d10 §12.1); also the reference set for tests (d19 §2.5).

The new-model wizard asks for them ranked for a modality and task (d21 "TaskWizard"): ``ranked()`` filters them, labels
the order and adds each graph's size from the static analysis.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from pydantic import BaseModel, Field

from backend.core.engines.ml.modalities.icons import modality_icon
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates_audio import audio_templates
from backend.core.engines.model_studio.templates_graph import graph_templates
from backend.core.engines.model_studio.templates_language import language_templates
from backend.core.engines.model_studio.templates_modern import modern_templates
from backend.core.engines.model_studio.templates_multimodal import multimodal_templates
from backend.core.engines.model_studio.templates_sequences import sequence_templates
from backend.core.engines.model_studio.templates_speech import speech_templates
from backend.core.engines.model_studio.templates_tokens import token_templates
from backend.core.engines.model_studio.templates_video import video_templates
from backend.core.engines.model_studio.validator import analyze, report

GAP = 110  # vertical spacing used for the default layout
FORECAST_WINDOW = 24  # the featurize stage's default window_size, so an unsized forecaster fits default windows


def _chain(
    name: str,
    inputs: list[dict[str, Any]],
    output: str,
    nodes: list[tuple[str, str, dict[str, Any]]],
    extra_edges: list[tuple[str, str]] | None = None,
    skip_chain: set[str] | None = None,
    symbols: dict[str, Any] | None = None,
    doc: str = "",
    offsets: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a package whose nodes form a chain from the first input, plus extra edges (residuals)."""
    skip_chain = skip_chain or set()
    offsets = offsets or {}
    edges: list[dict[str, str]] = []
    previous = f"$in:{inputs[0]['name']}"
    for node_id, _, _ in nodes:
        if node_id not in skip_chain:
            edges.append({"src": previous, "dst": f"{node_id}:{'a' if node_id in _binary_ids(nodes) else 'x'}"})
        previous = f"{node_id}:out"
    edges.append({"src": previous, "dst": f"$out:{output}"})
    for src, dst in extra_edges or []:
        edges.append({"src": src, "dst": dst})
    layout: dict[str, list[int]] = {f"$in:{p['name']}": [0, 0] for p in inputs}
    for i, (node_id, _, _) in enumerate(nodes, start=1):
        layout[node_id] = [offsets.get(node_id, 0), i * GAP]
    layout[f"$out:{output}"] = [0, (len(nodes) + 1) * GAP]
    return {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": name,
        "symbols": symbols or {"B": {"kind": "batch", "min": 1, "example": 8}},
        "definitions": {
            "Model": {
                "doc": doc,
                "inputs": inputs,
                "outputs": [{"name": output}],
                "nodes": [{"id": i, "uid": i, "op": op, "params": p} for i, op, p in nodes],
                "edges": edges,
            }
        },
        "submodels": {"model": {"definition": "Model"}},
        "layout": {"Model": layout},
    }


def _binary_ids(nodes: list[tuple[str, str, dict[str, Any]]]) -> set[str]:
    return {i for i, op, _ in nodes if op.startswith("core.math.")}


def _resnet(name: str, blocks: list[int], doc: str) -> dict[str, Any]:
    """A torchvision-style ResNet with basic blocks (ResNet-18: [2, 2, 2, 2], ResNet-34: [3, 4, 6, 3]), 1000-way head."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    layout: dict[str, list[int]] = {"$in:x": [0, 0]}

    def add(node_id: str, op: str, params: dict[str, Any], src: str, port: str = "x", x: int = 0) -> str:
        nodes.append({"id": node_id, "uid": node_id, "op": op, "params": params})
        edges.append({"src": src, "dst": f"{node_id}:{port}"})
        layout[node_id] = [x, len(layout) * GAP]
        return f"{node_id}:out"

    def conv(node_id: str, cin: int, cout: int, k: int, stride: int, src: str, x: int = 0) -> str:
        params = {"in_channels": cin, "out_channels": cout, "kernel_size": k, "stride": stride, "padding": k // 2}
        return add(node_id, "core.nn.Conv2d@1", {**params, "bias": False}, src, x=x)

    out = conv("conv1", 3, 64, 7, 2, "$in:x")
    out = add("bn1", "core.nn.BatchNorm2d@1", {"num_features": 64}, out)
    out = add("relu", "core.act.ReLU@1", {}, out)
    out = add("maxpool", "core.nn.MaxPool2d@1", {"kernel_size": 3, "stride": 2, "padding": 1}, out)
    channels = 64
    for stage, count in enumerate(blocks, start=1):
        width = 64 * 2 ** (stage - 1)
        for block in range(count):
            p = f"layer{stage}_{block}"
            stride = 2 if stage > 1 and block == 0 else 1
            shortcut = out
            if stride != 1 or channels != width:
                shortcut = conv(f"{p}_down", channels, width, 1, stride, out, x=-170)
                shortcut = add(f"{p}_down_bn", "core.nn.BatchNorm2d@1", {"num_features": width}, shortcut, x=-170)
            branch = conv(f"{p}_conv1", channels, width, 3, stride, out)
            branch = add(f"{p}_bn1", "core.nn.BatchNorm2d@1", {"num_features": width}, branch)
            branch = add(f"{p}_relu1", "core.act.ReLU@1", {}, branch)
            branch = conv(f"{p}_conv2", width, width, 3, 1, branch)
            branch = add(f"{p}_bn2", "core.nn.BatchNorm2d@1", {"num_features": width}, branch)
            out = add(f"{p}_add", "core.math.add@1", {}, branch, port="a")
            edges.append({"src": shortcut, "dst": f"{p}_add:b"})
            out = add(f"{p}_relu2", "core.act.ReLU@1", {}, out)
            channels = width
    out = add("avgpool", "core.nn.AdaptiveAvgPool2d@1", {"output_size": 1}, out)
    out = add("flatten", "core.tensor.Flatten@1", {}, out)
    out = add("fc", "core.nn.Linear@1", {"in_features": channels, "out_features": 1000}, out)
    edges.append({"src": out, "dst": "$out:logits"})
    layout["$out:logits"] = [0, len(layout) * GAP]
    return {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": name,
        # A fixed 224 × 224 input: symbolic sides through five downsamplings make the shape analysis very slow.
        "symbols": {"B": {"kind": "batch", "min": 1, "example": 32}},
        "definitions": {
            "Model": {
                "doc": doc,
                "inputs": [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, 224, 224]}}],
                "outputs": [{"name": "logits"}],
                "nodes": nodes,
                "edges": edges,
            }
        },
        "submodels": {"model": {"definition": "Model"}},
        "layout": {"Model": layout},
    }


def _templates() -> list[dict[str, Any]]:
    def mlp(name: str, output: str, outputs: int, doc: str) -> dict[str, Any]:
        return _chain(
            name,
            [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 16]}}],
            output,
            [
                ("fc1", "core.nn.Linear@1", {"in_features": 16, "out_features": 64}),
                ("act1", "core.act.ReLU@1", {}),
                ("drop", "core.nn.Dropout@1", {"p": 0.1}),
                ("fc2", "core.nn.Linear@1", {"in_features": 64, "out_features": 64}),
                ("act2", "core.act.ReLU@1", {}),
                ("head", "core.nn.Linear@1", {"in_features": 64, "out_features": outputs}),
            ],
            doc=doc,
        )

    regressor = mlp("mlp_regressor", "y", 1, "Two hidden layers for tabular regression.")
    classifier = mlp("mlp_classifier", "logits", 2, "Two hidden layers for tabular classification.")
    cnn = _chain(
        "small_resnet_cnn",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, "H", "W"]}}],
        "logits",
        [
            ("stem", "core.nn.Conv2d@1", {"in_channels": 3, "out_channels": 32, "kernel_size": 3, "padding": 1}),
            ("stem_bn", "core.nn.BatchNorm2d@1", {"num_features": 32}),
            ("stem_act", "core.act.ReLU@1", {}),
            (
                "conv1",
                "core.nn.Conv2d@1",
                {"in_channels": 32, "out_channels": 32, "kernel_size": 3, "padding": 1, "bias": False},
            ),
            ("bn1", "core.nn.BatchNorm2d@1", {"num_features": 32}),
            ("act1", "core.act.ReLU@1", {}),
            (
                "conv2",
                "core.nn.Conv2d@1",
                {"in_channels": 32, "out_channels": 32, "kernel_size": 3, "padding": 1, "bias": False},
            ),
            ("bn2", "core.nn.BatchNorm2d@1", {"num_features": 32}),
            ("residual", "core.math.add@1", {}),
            ("act2", "core.act.ReLU@1", {}),
            ("pool", "core.nn.MaxPool2d@1", {"kernel_size": 2}),
            ("gap", "core.nn.AdaptiveAvgPool2d@1", {"output_size": 1}),
            ("flatten", "core.tensor.Flatten@1", {}),
            ("head", "core.nn.Linear@1", {"in_features": 32, "out_features": 10}),
        ],
        extra_edges=[("stem_act:out", "residual:b")],
        symbols={
            "B": {"kind": "batch", "min": 1, "example": 8},
            "H": {"kind": "spatial", "min": 1, "example": 32},
            "W": {"kind": "spatial", "min": 1, "example": 32},
        },
        doc="Conv stem, one residual block, pooling and a linear classifier (CIFAR-10 sized).",
        offsets={"conv1": -170, "bn1": -170, "act1": -170, "conv2": -170, "bn2": -170},
    )
    c3d = _chain(
        "small_3d_cnn",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, "T", "H", "W"]}}],
        "logits",
        [
            ("conv1", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": 16, "padding": 1, "padding_time": 1}),
            ("bn1", "core.nn.BatchNorm3d@1", {"num_features": 16}),
            ("act1", "core.act.ReLU@1", {}),
            ("pool1", "core.nn.MaxPool3d@1", {"kernel_size": 2, "kernel_size_time": 1}),
            ("conv2", "core.nn.Conv3d@1", {"in_channels": 16, "out_channels": 32, "padding": 1, "padding_time": 1}),
            ("bn2", "core.nn.BatchNorm3d@1", {"num_features": 32}),
            ("act2", "core.act.ReLU@1", {}),
            ("gap", "core.nn.AdaptiveAvgPool3d@1", {}),
            ("flatten", "core.tensor.Flatten@1", {}),
            ("head", "core.nn.Linear@1", {"in_features": 32, "out_features": 2}),
        ],
        symbols={
            "B": {"kind": "batch", "min": 1, "example": 4},
            "T": {"kind": "seq", "min": 1, "example": 8},
            "H": {"kind": "spatial", "min": 2, "example": 32},
            "W": {"kind": "spatial", "min": 2, "example": 32},
        },
        doc="Two 3D convolutions over frames and space, global pooling and a linear classifier: sees motion.",
    )
    layer = {"d_model": 96, "nhead": 4, "dim_feedforward": 192, "dropout": 0.0, "activation": "gelu", "norm_first": True}
    cube = {"kernel_size": 8, "stride": 8, "kernel_size_time": 2, "stride_time": 2}
    video_transformer = _chain(
        "video_transformer",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, 8, 32, 32]}}],
        "logits",
        [
            ("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": 96, **cube}),
            ("line_up", "core.tensor.Flatten@1", {"start_dim": 2}),
            ("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}),
            ("position", "core.nn.PositionalEmbedding@1", {"max_len": 64, "dim": 96}),
            ("block1", "core.attn.TransformerEncoderLayer@1", layer),
            ("block2", "core.attn.TransformerEncoderLayer@1", layer),
            ("norm", "core.nn.LayerNorm@1", {"normalized_shape": 96}),
            ("average", "core.tensor.mean@1", {"dim": 1}),
            ("head", "core.nn.Linear@1", {"in_features": 96, "out_features": 2}),
        ],
        symbols={"B": {"kind": "batch", "min": 1, "example": 4}},
        doc="A small video Transformer (ViViT style): 8 frames of 32 x 32 pixels are cut into 64 cubes of 2 frames by 8 x 8 "
        "pixels, each with a learned position in space and time, and every cube attends to every other one.",
    )
    lstm = _chain(
        "lstm_sequence_classifier",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", "T", 32]}}],
        "logits",
        [
            ("lstm", "core.nn.LSTM@1", {"input_size": 32, "hidden_size": 64}),
            ("last", "core.tensor.select@1", {"dim": 1, "index": -1}),
            ("head", "core.nn.Linear@1", {"in_features": 64, "out_features": 5}),
        ],
        symbols={"B": {"kind": "batch", "min": 1, "example": 8}, "T": {"kind": "seq", "min": 1, "example": 50}},
        doc="LSTM over a feature sequence; the last time step is classified.",
    )
    transformer = _chain(
        "transformer_text_classifier",
        [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
        "logits",
        [
            ("embed", "core.nn.Embedding@1", {"num_embeddings": 8000, "embedding_dim": 128}),
            ("block1", "core.attn.TransformerEncoderLayer@1", {"d_model": 128, "nhead": 4, "dim_feedforward": 512}),
            ("block2", "core.attn.TransformerEncoderLayer@1", {"d_model": 128, "nhead": 4, "dim_feedforward": 512}),
            ("norm", "core.nn.LayerNorm@1", {"normalized_shape": 128}),
            ("pool", "core.tensor.mean@1", {"dim": 1}),
            ("head", "core.nn.Linear@1", {"in_features": 128, "out_features": 2}),
        ],
        symbols={"B": {"kind": "batch", "min": 1, "example": 8}, "T": {"kind": "seq", "min": 1, "example": 128, "max": 128}},
        doc="Token embedding, two pre-norm Transformer encoder layers, mean pooling and a classifier (texts padded to T).",
    )
    tcn = _chain(
        "tcn_forecaster",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", FORECAST_WINDOW]}}],
        "y",
        [
            ("seq", "core.tensor.reshape@1", {"shape": [1, FORECAST_WINDOW]}),
            ("tcn1", "pack.temporal.TCNBlock@1", {"in_channels": 1, "out_channels": 32, "kernel_size": 3}),
            (
                "tcn2",
                "pack.temporal.TCNBlock@1",
                {"in_channels": 32, "out_channels": 32, "kernel_size": 3, "dilation": 4},
            ),
            ("last", "core.tensor.select@1", {"dim": -1, "index": -1}),
            ("head", "core.nn.Linear@1", {"in_features": 32, "out_features": 1}),
        ],
        doc=(
            "Window features [B, C*L] (featurize: <column>__t-<k>) reshaped to [B, C, L], two causal TCN blocks "
            "(dilation 1 and 4: 21 steps of receptive field), the last time step and one output per forecast step."
        ),
    )
    resnet18 = _resnet("resnet18", [2, 2, 2, 2], "ResNet-18: basic residual blocks [2, 2, 2, 2], 224 × 224 input.")
    resnet34 = _resnet("resnet34", [3, 4, 6, 3], "ResNet-34: basic residual blocks [3, 4, 6, 3], 224 × 224 input.")
    # modality / task_id: what the wizard ranks them for (None: any); rank: order within a modality (lower first).
    return [
        {
            "id": "mlp_regressor",
            "name": "MLP regressor",
            "task": "Tabular regression",
            "modality": "tabular",
            "task_id": "regression",
            "description": "Two hidden layers for tabular regression.",
            "rank": 1,
            "package": regressor,
        },
        {
            "id": "mlp_classifier",
            "name": "MLP classifier",
            "task": "Tabular classification",
            "modality": "tabular",
            "task_id": "classification",
            "description": "Two hidden layers that sort the rows of a table into classes.",
            "rank": 1,
            "package": classifier,
        },
        {
            "id": "small_resnet_cnn",
            "name": "Small CNN with a residual block",
            "task": "Image classification",
            "modality": "vision",
            "task_id": "classification",
            "description": "A small CNN with one residual block, sized for 32 × 32 images.",
            "rank": 3,
            "package": cnn,
        },
        {
            "id": "resnet18",
            "name": "ResNet-18",
            "task": "Image classification",
            "modality": "vision",
            "task_id": "classification",
            "description": "Residual CNN for 224 × 224 images, trained from scratch; a strong default for small image sets.",
            "rank": 1,
            "package": resnet18,
        },
        {
            "id": "resnet34",
            "name": "ResNet-34",
            "task": "Image classification",
            "modality": "vision",
            "task_id": "classification",
            "description": "Deeper ResNet; about 2× slower to train.",
            "rank": 2,
            "package": resnet34,
        },
        {
            "id": "small_3d_cnn",
            "name": "Small 3D CNN",
            "task": "Video classification",
            "modality": "video",
            "task_id": "classification",
            "description": "3D convolutions over clips of frames (featurize video first), for classes told apart by motion.",
            "rank": 1,
            "package": c3d,
        },
        {
            "id": "video_transformer",
            "name": "Video Transformer",
            "task": "Video classification",
            "modality": "video",
            "task_id": "classification",
            "description": "Clips cut into small cubes of space and time that attend to each other (8 frames of 32 x 32).",
            "rank": 2,
            "package": video_transformer,
        },
        {
            "id": "lstm_sequence_classifier",
            "name": "LSTM sequence classifier",
            "task": "Sequence classification",
            "modality": "time_series",
            "task_id": "classification",
            "description": "LSTM over a feature sequence; the last time step is classified.",
            "rank": 1,
            "package": lstm,
        },
        {
            "id": "tcn_forecaster",
            "name": "TCN forecaster",
            "task": "Time-series forecasting",
            "modality": "time_series",
            "task_id": "forecasting",
            "description": "Window features into two causal TCN blocks and a head with one output per forecast step.",
            "rank": 2,
            "package": tcn,
        },
        {
            "id": "transformer_text_classifier",
            "name": "Transformer text classifier",
            "task": "Text classification",
            "modality": "text",
            "task_id": "classification",
            "description": "Token embedding, two Transformer encoder layers, mean pooling and a classifier.",
            "rank": 1,
            "package": transformer,
        },
        {
            "id": "blank",
            "name": "Blank graph",
            "task": "Start from scratch",
            "modality": None,
            "task_id": None,
            "description": "One input and one output; you build the rest.",
            "rank": 99,
            "package": _chain(
                "my_model",
                [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 16]}}],
                "y",
                [("fc", "core.nn.Linear@1", {"in_features": 16, "out_features": 1})],
            ),
        },
    ]


def _gallery() -> list[dict[str, Any]]:
    """The templates above, the language / vision-transformer ones and the recent ones, with the blank graph last."""
    base = _templates()
    blank = [t for t in base if t["id"] == "blank"]
    return [t for t in base if t["id"] != "blank"] + language_templates() + modern_templates() + video_templates() + token_templates() + audio_templates() + speech_templates() + sequence_templates() + multimodal_templates() + graph_templates() + blank


TEMPLATES = _gallery()


def get_template(template_id: str) -> dict[str, Any] | None:
    return next((t for t in TEMPLATES if t["id"] == template_id), None)


class TemplateChoice(BaseModel):
    """One starting graph as GET /model-studio/templates lists it (d21 "TaskWizard", step "Start from")."""

    id: str
    name: str
    task: str = Field(description="task label, e.g. 'Image classification'")
    modality: str | None = Field(
        None, description="modality it is ranked for (vision, text, tabular, time_series); null: any"
    )
    task_id: str | None = Field(None, description="task it is ranked for, e.g. 'classification'; null: any")
    description: str = Field(description="one line under the name")
    icon: str = Field(description="name of the icon the UI draws for it: its modality's")
    rank_label: str | None = Field(
        None, description="badge when the list is ranked: 'Best match', 'Good' or 'Custom' (a graph for any task)"
    )
    pretrained: bool = Field(False, description="whether pretrained weights come with it")
    parameters: int | None = Field(None, description="parameter count from the static analysis")
    training_bytes_estimate: int | None = Field(
        None,
        description="peak training memory estimate (weights, gradients, AdamW state, activations) at batch_example",
    )
    batch_example: int | None = Field(None, description="batch size the estimate assumes")
    package: dict[str, Any] | None = Field(None, description="the starter graph (MGIR); left out of ranked lists")


@cache
def _size(template_id: str) -> dict[str, Any]:
    """Parameters and training-memory estimate of a template, from the static analysis (cached: templates are fixed)."""
    template = get_template(template_id)
    if template is None:
        return {}
    summary = report(analyze(ModelPackage.model_validate(template["package"])))["summary"]
    return {key: summary.get(key) for key in ("parameters", "training_bytes_estimate", "batch_example")}


def _choice(template: dict[str, Any], **extra: Any) -> TemplateChoice:
    fields = {k: v for k, v in template.items() if k in TemplateChoice.model_fields}
    icon = modality_icon(template["modality"])
    return TemplateChoice(**{"icon": icon, **fields, **_size(template["id"]), **extra})


def listed() -> list[TemplateChoice]:
    """Every template with its graph, in catalogue order (the Model Studio gallery)."""
    return [_choice(t) for t in TEMPLATES]


def ranked(modality: str | None, task_id: str | None) -> list[TemplateChoice]:
    """Templates for a modality and task, best first, then the blank graph; without the graphs."""
    fitting = [
        t
        for t in TEMPLATES
        if t["modality"] is not None
        and (modality is None or t["modality"] == modality)
        and (task_id is None or t["task_id"] == task_id)
    ]
    fitting.sort(key=lambda t: t["rank"])
    choices = [_choice(t, rank_label="Best match" if i == 0 else "Good", package=None) for i, t in enumerate(fitting)]
    blank = [t for t in TEMPLATES if t["modality"] is None]
    return choices + [_choice(t, rank_label="Custom", package=None) for t in blank]
