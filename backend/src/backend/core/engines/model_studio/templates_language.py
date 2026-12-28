"""Starter graphs for language models and the vision transformer (B7): GPT, Llama-style, Mamba, MoE, BERT and ViT-Tiny;
and for several inputs (C4): an encoder-decoder Transformer and an image + question classifier.

The language models take int64 token ids ``[B, T]`` (``T`` up to ``BLOCK``) and return logits over ``VOCAB`` tokens;
their output head shares the embedding's weight (``shares``). ``VOCAB`` fits a tokenizer of up to 8000 tokens and the
UTF-8 byte codec. They are small on purpose: widths, depths and the vocabulary are parameters to raise.
"""

from __future__ import annotations

from typing import Any

GAP, SIDE = 110, 190  # canvas spacing: rows, and the column of residual branches
VOCAB, BLOCK, WIDTH, HEADS, FFN = 8000, 128, 128, 4, 512
VIT_WIDTH, VIT_DEPTH, VIT_HEADS, VIT_FFN = 192, 12, 3, 768  # ViT-Tiny (Touvron et al. 2021)
VIT_IMAGE, VIT_PATCH, VIT_CLASSES = 32, 4, 10
SEQ_BLOCK, ANSWERS = 64, 10  # the seq2seq template's longest source and target; the image-question answer classes
CLIP_FRAMES, CLIP_SIDE, QUESTION, ANSWER = 8, 48, 32, 24  # the video question template: frames, pixels, letters
CAPTION_IMAGE, CAPTION_PATCH = 64, 8  # the captioning template's picture side and patch side


class _Graph:
    """A package built node by node: ``add`` wires a node's inputs and returns its output endpoint."""

    def __init__(self, name: str, doc: str, inputs: list[dict[str, Any]], symbols: dict[str, Any]) -> None:
        self.name, self.doc, self.inputs, self.symbols = name, doc, inputs, symbols
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, str]] = []
        # A second input goes one column over and one row up: a column is narrower than a node on the canvas.
        self.layout: dict[str, list[int]] = {f"$in:{p['name']}": [i * SIDE, -i * GAP] for i, p in enumerate(inputs)}

    def add(
        self,
        node_id: str,
        op: str,
        params: dict[str, Any],
        sources: dict[str, str],
        side: int = 0,
        shares: str | None = None,
        out: str = "out",
    ) -> str:
        node: dict[str, Any] = {"id": node_id, "uid": node_id, "op": op, "params": params}
        if shares:
            node["shares"] = shares
        self.nodes.append(node)
        self.edges.extend({"src": src, "dst": f"{node_id}:{port}"} for port, src in sources.items())
        self.layout[node_id] = [side * SIDE, len(self.nodes) * GAP]
        return f"{node_id}:{out}"

    def package(self, outputs: dict[str, str]) -> dict[str, Any]:
        for i, (name, src) in enumerate(outputs.items()):
            self.edges.append({"src": src, "dst": f"$out:{name}"})
            self.layout[f"$out:{name}"] = [i * SIDE, (len(self.nodes) + 1) * GAP]
        return {
            "mgir_version": "0.1.0",
            "kind": "model_package",
            "name": self.name,
            "symbols": self.symbols,
            "definitions": {
                "Model": {
                    "doc": self.doc,
                    "inputs": self.inputs,
                    "outputs": [{"name": n} for n in outputs],
                    "nodes": self.nodes,
                    "edges": self.edges,
                }
            },
            "submodels": {"model": {"definition": "Model"}},
            "layout": {"Model": self.layout},
        }


def _token_graph(name: str, doc: str) -> tuple[_Graph, str]:
    g = _Graph(
        name,
        doc,
        [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "T": {"kind": "seq", "min": 1, "example": BLOCK, "max": BLOCK},
        },
    )
    return g, g.add(
        "embed", "core.nn.Embedding@1", {"num_embeddings": VOCAB, "embedding_dim": WIDTH}, {"x": "$in:tokens"}
    )


def _residual(g: _Graph, prefix: str, x: str, norm: str, mixer: tuple[str, dict[str, Any]], out: str = "out") -> str:
    """``x + mixer(norm(x))`` (a pre-norm residual block); returns the sum."""
    normed = g.add(f"{prefix}_norm", norm, {"normalized_shape": WIDTH}, {"x": x}, side=1)
    mixed = g.add(f"{prefix}_mix", mixer[0], mixer[1], {"x": normed}, side=1, out=out)
    return g.add(f"{prefix}_add", "core.math.add@1", {}, {"a": x, "b": mixed})


def _tied_head(g: _Graph, x: str, norm: str) -> str:
    x = g.add("final_norm", norm, {"normalized_shape": WIDTH}, {"x": x})
    return g.add(
        "head",
        "core.nn.Linear@1",
        {"in_features": WIDTH, "out_features": VOCAB, "bias": False},
        {"x": x},
        shares="embed",
    )


def tiny_gpt() -> dict[str, Any]:
    g, x = _token_graph(
        "tiny_gpt",
        "GPT-2-style decoder: token and learned position embeddings, two pre-norm causal Transformer layers, LayerNorm "
        "and an output head tied to the embedding.",
    )
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": BLOCK, "dim": WIDTH}, {"x": x})
    for i in (1, 2):
        params = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.0, "causal": True}
        x = g.add(f"block{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": x})
    return g.package({"logits": _tied_head(g, x, "core.nn.LayerNorm@1")})


def tiny_llama() -> dict[str, Any]:
    g, x = _token_graph(
        "tiny_llama",
        "Llama-style decoder: RMSNorm pre-norm blocks with causal grouped-query attention (4 query, 2 key/value heads) "
        "and rotary positions, SwiGLU feed-forward, and an output head tied to the embedding.",
    )
    attention = {
        "embed_dim": WIDTH,
        "num_heads": HEADS,
        "num_kv_heads": HEADS // 2,
        "causal": True,
        "rope": True,
        "bias": False,
    }
    for i in (1, 2):
        x = _residual(g, f"attn{i}", x, "core.nn.RMSNorm@1", ("core.attn.MultiheadSelfAttention@1", attention))
        mlp = {"dim": WIDTH, "hidden": 344, "activation": "swiglu"}
        x = _residual(g, f"mlp{i}", x, "core.nn.RMSNorm@1", ("core.nn.GatedMLP@1", mlp))
    return g.package({"logits": _tied_head(g, x, "core.nn.RMSNorm@1")})


def mamba_lm() -> dict[str, Any]:
    g, x = _token_graph(
        "mamba_lm",
        "Mamba language model: two residual blocks of RMSNorm and a selective state-space mixer (no attention, no "
        "position embedding: the scan is causal and ordered), and an output head tied to the embedding.",
    )
    for i in (1, 2):
        x = _residual(g, f"mamba{i}", x, "core.nn.RMSNorm@1", ("pack.ssm.MambaBlock@1", {"d_model": WIDTH}))
    return g.package({"logits": _tied_head(g, x, "core.nn.RMSNorm@1")})


def moe_decoder() -> dict[str, Any]:
    g, x = _token_graph(
        "moe_decoder",
        "Mixture-of-experts decoder: pre-norm causal attention and a top-2 of 4 experts feed-forward per block; the "
        "blocks' load-balancing losses are summed into a second output, aux_loss, which training adds to the loss.",
    )
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": BLOCK, "dim": WIDTH}, {"x": x})
    attention = {"embed_dim": WIDTH, "num_heads": HEADS, "causal": True}
    experts = {"dim": WIDTH, "hidden": 256, "num_experts": 4, "top_k": 2}
    aux: list[str] = []
    for i in (1, 2):
        x = _residual(g, f"attn{i}", x, "core.nn.LayerNorm@1", ("core.attn.MultiheadSelfAttention@1", attention))
        x = _residual(g, f"moe{i}", x, "core.nn.LayerNorm@1", ("pack.moe.MixtureOfExperts@1", experts))
        aux.append(f"moe{i}_mix:aux_loss")
    total = g.add("aux_total", "core.math.add@1", {}, {"a": aux[0], "b": aux[1]}, side=2)
    return g.package({"logits": _tied_head(g, x, "core.nn.LayerNorm@1"), "aux_loss": total})


def bert_mlm() -> dict[str, Any]:
    g, x = _token_graph(
        "bert_mlm",
        "BERT-style encoder for masked language modeling: token and position embeddings, LayerNorm, two post-norm "
        "Transformer encoder layers (no causal mask), the MLM head's dense + GELU + LayerNorm, and output logits tied "
        "to the embedding.",
    )
    x = g.add("positions", "core.nn.PositionalEmbedding@1", {"max_len": BLOCK, "dim": WIDTH}, {"x": x})
    x = g.add("embed_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-12}, {"x": x})
    for i in (1, 2):
        params = {
            "d_model": WIDTH,
            "nhead": HEADS,
            "dim_feedforward": FFN,
            "dropout": 0.1,
            "activation": "gelu",
            "norm_first": False,
        }
        x = g.add(f"layer{i}", "core.attn.TransformerEncoderLayer@1", params, {"x": x})
    x = g.add("mlm_dense", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": WIDTH}, {"x": x})
    x = g.add("mlm_act", "core.act.GELU@1", {}, {"x": x})
    x = g.add("mlm_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH, "eps": 1e-12}, {"x": x})
    logits = g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": VOCAB}, {"x": x}, shares="embed")
    return g.package({"logits": logits})


def vit_tiny() -> dict[str, Any]:
    g = _Graph(
        "vit_tiny",
        f"ViT-Tiny (width {VIT_WIDTH}, {VIT_DEPTH} layers, {VIT_HEADS} heads): {VIT_PATCH} x {VIT_PATCH} patches of a "
        f"{VIT_IMAGE} x {VIT_IMAGE} image, a class token and learned positions, pre-norm Transformer encoder layers, "
        "LayerNorm on the class token and a linear classifier. For 224 x 224 images set patch_size 16 and tokens 197.",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 3, VIT_IMAGE, VIT_IMAGE]}}],
        {"B": {"kind": "batch", "min": 1, "example": 32}},
    )
    tokens = (VIT_IMAGE // VIT_PATCH) ** 2 + 1
    x = g.add(
        "patches",
        "pack.vision.PatchEmbedding@1",
        {"in_channels": 3, "embed_dim": VIT_WIDTH, "patch_size": VIT_PATCH},
        {"x": "$in:x"},
    )
    x = g.add("cls_pos", "pack.vision.ClassTokenPosition@1", {"dim": VIT_WIDTH, "tokens": tokens}, {"x": x})
    for i in range(1, VIT_DEPTH + 1):
        params = {
            "d_model": VIT_WIDTH,
            "nhead": VIT_HEADS,
            "dim_feedforward": VIT_FFN,
            "dropout": 0.0,
            "activation": "gelu",
            "norm_first": True,
        }
        x = g.add(f"layer{i}", "core.attn.TransformerEncoderLayer@1", params, {"x": x})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": VIT_WIDTH, "eps": 1e-6}, {"x": x})
    x = g.add("cls", "core.tensor.select@1", {"dim": 1, "index": 0}, {"x": x})
    logits = g.add("head", "core.nn.Linear@1", {"in_features": VIT_WIDTH, "out_features": VIT_CLASSES}, {"x": x})
    return g.package({"logits": logits})


def transformer_seq2seq() -> dict[str, Any]:
    """The base Transformer of Vaswani et al. (2017), small: post-norm encoder and decoder layers with ReLU, sinusoidal
    positions, and one embedding shared by source, target and the output head."""
    g = _Graph(
        "transformer_seq2seq",
        "Encoder-decoder Transformer (Attention Is All You Need, small): source and target token embeddings with "
        "sinusoidal positions, two post-norm encoder layers, two causal decoder layers with cross-attention to the "
        "encoder, and an output head; source embedding, target embedding and head share one weight. Train with the "
        "seq2seq program on (source, target) pairs.",
        [
            {"name": "source", "type": {"dtype": "int64", "shape": ["B", "S"]}},
            {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "S": {"kind": "seq", "min": 1, "example": SEQ_BLOCK, "max": SEQ_BLOCK},
            "T": {"kind": "seq", "min": 1, "example": SEQ_BLOCK, "max": SEQ_BLOCK},
        },
    )
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.1, "activation": "relu"}
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    x = g.add("src_embed", "core.nn.Embedding@1", embed, {"x": "$in:source"})
    x = g.add("src_pos", "core.nn.SinusoidalPositionalEncoding@1", {"dim": WIDTH}, {"x": x})
    for i in (1, 2):
        x = g.add(f"encoder{i}", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": False}, {"x": x})
    memory = x
    y = g.add("tgt_embed", "core.nn.Embedding@1", embed, {"x": "$in:target_in"}, side=1, shares="src_embed")
    y = g.add("tgt_pos", "core.nn.SinusoidalPositionalEncoding@1", {"dim": WIDTH}, {"x": y}, side=1)
    for i in (1, 2):
        params = {**layer, "norm_first": False, "causal": True, "cross_attention": True}
        y = g.add(f"decoder{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": y, "memory": memory}, side=1)
    head = {"in_features": WIDTH, "out_features": VOCAB, "bias": False}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": y}, side=1, shares="src_embed")})


def image_captioner() -> dict[str, Any]:
    """A picture's patches read by a Transformer encoder, and a causal decoder that writes what they show."""
    patches = (CAPTION_IMAGE // CAPTION_PATCH) ** 2
    g = _Graph(
        "image_captioner",
        f"Image to text: a {CAPTION_IMAGE} x {CAPTION_IMAGE} picture cut into {patches} patches with learned positions, two "
        "pre-norm encoder layers, and two causal decoder layers that look at the patches while they write the caption. The "
        "decoder's embedding and the output head share one weight. Train with the seq2seq program on records that hold a "
        "picture's file ('image') and its caption (target_field).",
        [
            {"name": "image", "type": {"dtype": "float32", "shape": ["B", 3, CAPTION_IMAGE, CAPTION_IMAGE]}},
            {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "T": {"kind": "seq", "min": 1, "example": SEQ_BLOCK, "max": SEQ_BLOCK},
        },
    )
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.0, "activation": "gelu"}
    cut = {"in_channels": 3, "embed_dim": WIDTH, "patch_size": CAPTION_PATCH}
    x = g.add("patches", "pack.vision.PatchEmbedding@1", cut, {"x": "$in:image"})
    x = g.add("patch_pos", "core.nn.PositionalEmbedding@1", {"max_len": patches, "dim": WIDTH}, {"x": x})
    for i in (1, 2):
        x = g.add(f"encoder{i}", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": True}, {"x": x})
    memory = g.add("seen", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    y = g.add("embed", "core.nn.Embedding@1", embed, {"x": "$in:target_in"}, side=1)
    y = g.add("text_pos", "core.nn.PositionalEmbedding@1", {"max_len": SEQ_BLOCK, "dim": WIDTH}, {"x": y}, side=1)
    for i in (1, 2):
        params = {**layer, "norm_first": True, "causal": True, "cross_attention": True}
        y = g.add(f"decoder{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": y, "memory": memory}, side=1)
    y = g.add("final_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": y}, side=1)
    head = {"in_features": WIDTH, "out_features": VOCAB, "bias": False}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": y}, side=1, shares="embed")})


def video_question_answerer() -> dict[str, Any]:
    """A clip cut into cubes and a question's letters, read together; a causal decoder writes the answer."""
    frames, side, patch, seconds = CLIP_FRAMES, CLIP_SIDE, 8, 2
    cubes = (frames // seconds) * (side // patch) ** 2
    g = _Graph(
        "video_question_answerer",
        f"Answers questions about a clip: {frames} frames of {side} x {side} pixels are cut into {cubes} cubes of "
        f"{seconds} frames, a question into its letters, and two pre-norm encoder layers read both in one row. Two causal "
        "decoder layers look back at them while they write the answer. Train with the seq2seq program on records that "
        "hold a video file ('video'), a 'question' and the answer (target_field).",
        [
            {"name": "video", "type": {"dtype": "float32", "shape": ["B", 3, frames, side, side]}},
            {"name": "question", "type": {"dtype": "int64", "shape": ["B", "Q"]}},
            {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "Q": {"kind": "seq", "min": 1, "example": QUESTION, "max": QUESTION},
            "T": {"kind": "seq", "min": 1, "example": ANSWER, "max": ANSWER},
        },
    )
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": FFN, "dropout": 0.0, "activation": "gelu"}
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    cut = {"kernel_size": patch, "stride": patch, "kernel_size_time": seconds, "stride_time": seconds}
    x = g.add("cubes", "core.nn.Conv3d@1", {"in_channels": 3, "out_channels": WIDTH, **cut}, {"x": "$in:video"})
    x = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": x})
    x = g.add("tokens", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})
    x = g.add("cube_pos", "core.nn.PositionalEmbedding@1", {"max_len": cubes, "dim": WIDTH}, {"x": x})
    q = g.add("ask", "core.nn.Embedding@1", embed, {"x": "$in:question"}, side=1)
    q = g.add("ask_pos", "core.nn.PositionalEmbedding@1", {"max_len": QUESTION, "dim": WIDTH}, {"x": q}, side=1)
    x = g.add("both", "core.math.concat@1", {"dim": 1}, {"a": x, "b": q})
    for i in (1, 2):
        x = g.add(f"encoder{i}", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": True}, {"x": x})
    memory = g.add("seen", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    y = g.add("embed", "core.nn.Embedding@1", embed, {"x": "$in:target_in"}, side=2)
    y = g.add("text_pos", "core.nn.PositionalEmbedding@1", {"max_len": ANSWER, "dim": WIDTH}, {"x": y}, side=2)
    for i in (1, 2):
        params = {**layer, "norm_first": True, "causal": True, "cross_attention": True}
        y = g.add(f"decoder{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": y, "memory": memory}, side=2)
    y = g.add("final_norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": y}, side=2)
    head = {"in_features": WIDTH, "out_features": VOCAB, "bias": False}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": y}, side=2, shares="embed")})


def image_question_classifier() -> dict[str, Any]:
    """Two inputs: a small CNN over the image and a Transformer encoder over the question, joined to pick an answer."""
    g = _Graph(
        "image_question_classifier",
        "Image + question to an answer class (two inputs): a two-block CNN pooled to a vector, a token embedding and "
        "Transformer encoder layer averaged over the question, concatenated and classified. Train with the records "
        "program: map 'image' to the image-file field and 'question' to the text field (input_map).",
        [
            {"name": "image", "type": {"dtype": "float32", "shape": ["B", 3, 32, 32]}},
            {"name": "question", "type": {"dtype": "int64", "shape": ["B", "T"]}},
        ],
        {"B": {"kind": "batch", "min": 1, "example": 16}, "T": {"kind": "seq", "min": 1, "example": 32, "max": 32}},
    )
    x = "$in:image"
    channels = 3
    for i, width in ((1, 16), (2, 32)):
        conv = {"in_channels": channels, "out_channels": width, "kernel_size": 3, "padding": 1}
        x = g.add(f"conv{i}", "core.nn.Conv2d@1", conv, {"x": x})
        x = g.add(f"relu{i}", "core.act.ReLU@1", {}, {"x": x})
        x = g.add(f"pool{i}", "core.nn.MaxPool2d@1", {"kernel_size": 2}, {"x": x})
        channels = width
    x = g.add("gap", "core.nn.AdaptiveAvgPool2d@1", {"output_size": 1}, {"x": x})
    image = g.add("image_vec", "core.tensor.Flatten@1", {}, {"x": x})
    q = g.add(
        "q_embed", "core.nn.Embedding@1", {"num_embeddings": VOCAB, "embedding_dim": 32}, {"x": "$in:question"}, side=1
    )
    layer = {"d_model": 32, "nhead": 4, "dim_feedforward": 64, "dropout": 0.0}
    q = g.add("q_encoder", "core.attn.TransformerEncoderLayer@1", layer, {"x": q}, side=1)
    question = g.add("q_vec", "core.tensor.mean@1", {"dim": 1}, {"x": q}, side=1)
    x = g.add("join", "core.math.concat@1", {"dim": 1}, {"a": image, "b": question})
    x = g.add("fc", "core.nn.Linear@1", {"in_features": 64, "out_features": 64}, {"x": x})
    x = g.add("fc_relu", "core.act.ReLU@1", {}, {"x": x})
    logits = g.add("head", "core.nn.Linear@1", {"in_features": 64, "out_features": ANSWERS}, {"x": x})
    return g.package({"logits": logits})


def language_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    lm = {"modality": "text", "task": "Language modeling", "task_id": "language_modeling"}
    return [
        {
            "id": "tiny_gpt",
            "name": "Tiny GPT",
            **lm,
            "description": "Decoder-only Transformer (GPT-2 style) with a tied output head.",
            "rank": 1,
            "package": tiny_gpt(),
        },
        {
            "id": "tiny_llama",
            "name": "Tiny Llama-style decoder",
            **lm,
            "description": "RMSNorm, rotary positions, SwiGLU, grouped-query attention and a tied head.",
            "rank": 2,
            "package": tiny_llama(),
        },
        {
            "id": "mamba_lm",
            "name": "Mamba language model",
            **lm,
            "description": "Selective state-space blocks instead of attention.",
            "rank": 3,
            "package": mamba_lm(),
        },
        {
            "id": "moe_decoder",
            "name": "Mixture-of-experts decoder",
            **lm,
            "description": "Causal attention with top-2 routed expert MLPs and a load-balancing loss.",
            "rank": 4,
            "package": moe_decoder(),
        },
        {
            "id": "bert_mlm",
            "name": "BERT-style encoder (masked LM)",
            "modality": "text",
            "task": "Masked language modeling",
            "task_id": "masked_language_modeling",
            "description": "Bidirectional Transformer encoder trained to fill in masked tokens.",
            "rank": 1,
            "package": bert_mlm(),
        },
        {
            "id": "transformer_seq2seq",
            "name": "Transformer (encoder-decoder)",
            "modality": "text",
            "task": "Sequence to sequence",
            "task_id": "seq2seq",
            "description": "Attention Is All You Need, small: translation or summarisation from (source, target) pairs.",
            "rank": 1,
            "package": transformer_seq2seq(),
        },
        {
            "id": "image_captioner",
            "name": "Image captioner",
            "modality": "image_text",
            "task": "Image captioning",
            "task_id": "image_captioning",
            "description": "Patches read by a Transformer encoder, and a decoder that writes what they show.",
            "package": image_captioner(),
        },
        {
            "id": "video_question_answerer",
            "name": "Video question answerer",
            "modality": "video_text",
            "task": "Video question answering",
            "task_id": "seq2seq",
            "description": "A clip and a question in, a written answer out.",
            "package": video_question_answerer(),
        },
        {
            "id": "image_question_classifier",
            "name": "Image + question classifier",
            "modality": "vision",
            "task": "Visual question answering",
            "task_id": "visual_question_answering",
            "description": "Two inputs, an image and a question, to one of the answer classes.",
            "rank": 1,
            "package": image_question_classifier(),
        },
        {
            "id": "vit_tiny",
            "name": "ViT-Tiny",
            "task": "Image classification",
            "modality": "vision",
            "task_id": "classification",
            "description": "Vision Transformer (ViT-Tiny sizes) for 32 × 32 images; change the patch size for larger ones.",
            "rank": 4,
            "package": vit_tiny(),
        },
    ]
