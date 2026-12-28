"""Starter graphs that turn sound into a sequence or are one: speech recognition with a decoder (program ``seq2seq``) and
without one (program ``ctc``), and music written as text (program ``language_modeling``)."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_audio import FRAMES, MELS
from backend.core.engines.model_studio.templates_language import FFN, HEADS, WIDTH, _Graph
from backend.core.engines.model_studio.templates_video import VOCAB

STRIDE = 2  # 20 ms of sound become one position
MOMENTS = FRAMES // STRIDE
TRANSCRIPT = 32
SCORE = 192
LAYER = {
    "d_model": WIDTH,
    "nhead": HEADS,
    "dim_feedforward": FFN,
    "dropout": 0.1,
    "activation": "gelu",
    "norm_first": True,
}
RECORDING = {"name": "audio", "type": {"dtype": "float32", "shape": ["B", 1, MELS, FRAMES]}}
BATCH = {"B": {"kind": "batch", "min": 1, "example": 8}}


def _listen(g: _Graph, layers: int) -> str:
    """The encoder of Whisper, small: two convolutions over time, then Transformer layers."""
    x = g.add("bands", "core.tensor.Flatten@1", {"start_dim": 1, "end_dim": 2}, {"x": "$in:audio"})
    conv = {"out_channels": WIDTH, "kernel_size": 3, "padding": 1}
    x = g.add("hear", "core.nn.Conv1d@1", {"in_channels": MELS, **conv}, {"x": x})
    x = g.add("hear_act", "core.act.GELU@1", {}, {"x": x})
    x = g.add("shorten", "core.nn.Conv1d@1", {"in_channels": WIDTH, "stride": STRIDE, **conv}, {"x": x})
    x = g.add("shorten_act", "core.act.GELU@1", {}, {"x": x})
    x = g.add("moments", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": x})
    x = g.add("places", "core.nn.PositionalEmbedding@1", {"max_len": MOMENTS, "dim": WIDTH}, {"x": x})
    for i in range(1, layers + 1):
        x = g.add(f"encoder{i}", "core.attn.TransformerEncoderLayer@1", LAYER, {"x": x})
    return g.add("heard", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})


def speech_recognizer() -> dict[str, Any]:
    g = _Graph(
        "speech_recognizer",
        f"Speech recognition with an encoder and a decoder (small, after Whisper): a log-mel spectrogram of {MELS} bands and "
        f"{FRAMES} moments, 1.3 seconds of sound, is read by two convolutions and two encoder layers. Two decoder layers look "
        "back at it while they write the text. Train with the seq2seq program on records with a WAV file ('audio') and its "
        "text (target_field).",
        [RECORDING, {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
        {**BATCH, "T": {"kind": "seq", "min": 1, "example": TRANSCRIPT, "max": TRANSCRIPT}},
    )
    memory = _listen(g, 2)
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    y = g.add("embed", "core.nn.Embedding@1", embed, {"x": "$in:target_in"}, side=1)
    y = g.add("text_places", "core.nn.PositionalEmbedding@1", {"max_len": TRANSCRIPT, "dim": WIDTH}, {"x": y}, side=1)
    params = {**LAYER, "causal": True, "cross_attention": True}
    for i in (1, 2):
        y = g.add(f"decoder{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": y, "memory": memory}, side=1)
    y = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": y}, side=1)
    head = {"in_features": WIDTH, "out_features": VOCAB}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": y}, side=1)})


def speech_ctc() -> dict[str, Any]:
    g = _Graph(
        "speech_ctc",
        f"Speech recognition without a decoder (CTC, small): the same sound as the speech recognizer, read by two "
        f"convolutions and four encoder layers. For each of {MOMENTS} moments it guesses a letter or a blank, all at once. "
        "Train with the ctc program on records with a WAV file ('audio') and its text (target_field).",
        [RECORDING],
        BATCH,
    )
    x = _listen(g, 4)
    return g.package(
        {"logits": g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": VOCAB + 1}, {"x": x})}
    )


def score_writer() -> dict[str, Any]:
    g = _Graph(
        "score_writer",
        f"Symbolic music (small): a causal Transformer that writes a melody as text, sign by sign, up to {SCORE} signs. "
        "Train with the language_modeling program on a file of written tunes; it needs no tokenizer.",
        [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}],
        {**BATCH, "T": {"kind": "seq", "min": 1, "example": SCORE, "max": SCORE}},
    )
    embed = {"num_embeddings": VOCAB, "embedding_dim": WIDTH}
    x = g.add("embed", "core.nn.Embedding@1", embed, {"x": "$in:tokens"})
    x = g.add("places", "core.nn.PositionalEmbedding@1", {"max_len": SCORE, "dim": WIDTH}, {"x": x})
    for i in range(1, 5):
        x = g.add(f"layer{i}", "core.attn.TransformerDecoderLayer@1", {**LAYER, "causal": True}, {"x": x})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    head = {"in_features": WIDTH, "out_features": VOCAB}
    return g.package({"logits": g.add("head", "core.nn.Linear@1", head, {"x": x})})


def sequence_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    speech = {"modality": "audio", "task": "Speech recognition", "rank": 7}
    return [
        {
            "id": "speech_recognizer",
            "name": "Speech recognition",
            **speech,
            "task_id": "seq2seq",
            "description": "Listens to a recording and writes down what is said.",
            "package": speech_recognizer(),
        },
        {
            "id": "speech_ctc",
            "name": "Speech recognition (CTC)",
            **speech,
            "task_id": "ctc",
            "description": "Hears a letter or nothing at every moment, all at once: small and fast.",
            "package": speech_ctc(),
        },
        {
            "id": "score_writer",
            "name": "Symbolic music",
            "modality": "audio",
            "task": "Music as notes",
            "task_id": "language_modeling",
            "rank": 7,
            "description": "Writes melodies as notes, as a language model writes words.",
            "package": score_writer(),
        },
    ]
