"""Sizes and parts that the starter graphs of several kinds of data share: sound, clips and pictures with texts are read
by one another's generators, so their tokens and texts must have the same sizes."""

from __future__ import annotations

from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph

DIT_IMAGE, DIT_PATCH, DIT_DEPTH = 32, 4, 4
DIT_FEATURES = 16  # channels per pixel before the last layer
INSTRUCTION = 32  # letters
VOCAB = 260  # bytes and the special ids of the byte codec
VAE_WIDTH = 96  # channels inside the autoencoders and tokenizers
QUANT_CHANNELS, QUANT_LEVELS = 4, 5
TOKENS = QUANT_LEVELS**QUANT_CHANNELS  # the vocabulary of the picture and clip tokenizers
CLIP_FRAMES, CUBE_FRAMES = 8, 2
CLIP_TOKENS = (CLIP_FRAMES // CUBE_FRAMES) * (DIT_IMAGE // DIT_PATCH) ** 2


def instruction_vector(g: _Graph) -> str:
    """The instruction as one vector: its letters, read by one encoder layer and averaged."""
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    y = g.add("letters", "core.nn.Embedding@1", embed, {"x": "$in:instruction"}, side=2)
    y = g.add("letter_pos", "core.nn.PositionalEmbedding@1", {"max_len": INSTRUCTION, "dim": WIDTH}, {"x": y}, side=2)
    layer = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": 4 * WIDTH, "dropout": 0.0, "activation": "gelu"}
    y = g.add("read", "core.attn.TransformerEncoderLayer@1", {**layer, "norm_first": True}, {"x": y}, side=2)
    return g.add("meaning", "core.tensor.mean@1", {"dim": 1}, {"x": y}, side=2)
