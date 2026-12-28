"""Starter graphs that make sound as tokens: a neural codec for waveforms, a tokenizer for spectrograms, and decoders that
write the tokens on their own, from a text (speech, music) or from another recording (programs of ``token_programs``)."""

from __future__ import annotations

from typing import Any

from backend.core.engines.model_studio.templates_audio import FRAMES, MELS
from backend.core.engines.model_studio.templates_language import HEADS, WIDTH, _Graph
from backend.core.engines.model_studio.templates_video import INSTRUCTION, VAE_WIDTH, VOCAB

CHANNELS, LEVELS = 5, 5
TOKENS = LEVELS**CHANNELS  # the vocabulary of both tokenizers
BANDS, MOMENTS = 16, 4  # a token stands for 16 mel bands and 40 ms
ROWS, COLUMNS = MELS // BANDS, FRAMES // MOMENTS
SOUND_TOKENS = ROWS * COLUMNS
WAVE = 8192  # samples: one second at 8 kHz
STRIDES = (4, 4, 2)  # of the codec: a token for every 32 samples
WAVE_TOKENS = WAVE // 32
LAYERS = 4
LAYER = {"d_model": WIDTH, "nhead": HEADS, "dim_feedforward": 4 * WIDTH, "dropout": 0.1, "activation": "gelu"}
PRE_NORM = {**LAYER, "norm_first": True}


def _residual(g: _Graph, name: str, x: str, conv: str) -> str:
    y = g.add(f"{name}_norm", "core.nn.GroupNorm@1", {"num_groups": 8, "num_channels": VAE_WIDTH}, {"x": x})
    y = g.add(f"{name}_act", "core.act.SiLU@1", {}, {"x": y})
    same = {"in_channels": VAE_WIDTH, "out_channels": VAE_WIDTH, "kernel_size": 3, "padding": 1}
    y = g.add(f"{name}_conv", conv, same, {"x": y})
    return g.add(f"{name}_add", "core.math.add@1", {}, {"a": x, "b": y})


def _quantized(g: _Graph, x: str, conv: str) -> str:
    narrow = {"in_channels": VAE_WIDTH, "out_channels": CHANNELS, "kernel_size": 1}
    x = g.add("narrow", conv, narrow, {"x": x})
    return g.add("quantize", "pack.quant.FiniteScalar@1", {"channels": CHANNELS, "levels": LEVELS}, {"x": x})


def sound_tokenizer() -> dict[str, Any]:
    g = _Graph(
        "sound_tokenizer",
        f"Sound tokenizer (small): a log-mel spectrogram of {MELS} bands and {FRAMES} moments, 1.3 seconds of sound, becomes "
        f"{SOUND_TOKENS} tokens out of {TOKENS}, moment after moment, and is rebuilt from them. Train it with the tokenizer "
        "program, then let a token generator write speech or music.",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 1, MELS, FRAMES]}}],
        {"B": {"kind": "batch", "min": 1, "example": 8}},
    )
    patch = {"kernel_size": [BANDS, MOMENTS], "stride": [BANDS, MOMENTS]}
    conv = "core.nn.Conv2d@1"
    x = g.add("patches", conv, {"in_channels": 1, "out_channels": VAE_WIDTH, **patch}, {"x": "$in:x"})
    x = _residual(g, "encode1", x, conv)
    x = _residual(g, "encode2", x, conv)
    x = g.add("time_first", "core.tensor.permute@1", {"dims": [0, 1, 3, 2]}, {"x": x})
    x = _quantized(g, x, conv)
    x = g.add("bands_first", "core.tensor.permute@1", {"dims": [0, 1, 3, 2]}, {"x": x})
    widen = {"in_channels": CHANNELS, "out_channels": VAE_WIDTH, "kernel_size": 3, "padding": 1}
    x = g.add("widen", conv, widen, {"x": x})
    for i in (1, 2, 3):
        x = _residual(g, f"decode{i}", x, conv)
    grow = {"in_channels": VAE_WIDTH, "out_channels": 32, **patch}
    x = g.add("bands", "core.nn.ConvTranspose2d@1", grow, {"x": x})
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    blend = {"in_channels": 32, "out_channels": 1, "kernel_size": 3, "padding": 1}
    return g.package({"recon": g.add("blend", conv, blend, {"x": x}), "codes": "quantize:codes"})


def neural_codec() -> dict[str, Any]:
    g = _Graph(
        "neural_codec",
        f"Neural audio codec (small): the waveform itself, {WAVE} samples or one second, becomes {WAVE_TOKENS} tokens out of "
        f"{TOKENS} and is rebuilt from them. Train it with the tokenizer program, which compares waveforms and spectra.",
        [{"name": "x", "type": {"dtype": "float32", "shape": ["B", 1, WAVE]}}],
        {"B": {"kind": "batch", "min": 1, "example": 8}},
    )
    conv, grow = "core.nn.Conv1d@1", "core.nn.ConvTranspose1d@1"
    x = g.add(
        "listen", conv, {"in_channels": 1, "out_channels": VAE_WIDTH, "kernel_size": 7, "padding": 3}, {"x": "$in:x"}
    )
    for i, stride in enumerate(STRIDES, 1):
        x = _residual(g, f"encode{i}", x, conv)
        shape = {"in_channels": VAE_WIDTH, "out_channels": VAE_WIDTH, "kernel_size": 2 * stride, "stride": stride}
        x = g.add(f"shorten{i}", conv, {**shape, "padding": stride // 2}, {"x": x})
    x = _quantized(g, _residual(g, "encode4", x, conv), conv)
    widen = {"in_channels": CHANNELS, "out_channels": VAE_WIDTH, "kernel_size": 3, "padding": 1}
    x = _residual(g, "decode0", g.add("widen", conv, widen, {"x": x}), conv)
    for i, stride in enumerate(reversed(STRIDES), 1):
        shape = {"in_channels": VAE_WIDTH, "out_channels": VAE_WIDTH, "kernel_size": 2 * stride, "stride": stride}
        x = g.add(f"lengthen{i}", grow, {**shape, "padding": stride // 2}, {"x": x})
        x = _residual(g, f"decode{i}", x, conv)
    x = g.add("act", "core.act.SiLU@1", {}, {"x": x})
    speak = {"in_channels": VAE_WIDTH, "out_channels": 1, "kernel_size": 7, "padding": 3}
    return g.package({"recon": g.add("speak", conv, speak, {"x": x}), "codes": "quantize:codes"})


def _writer(name: str, description: str, length: int, given: str = "") -> dict[str, Any]:
    """A causal Transformer over sound tokens that may look at a text (``given`` = "text") or a recording ("source")."""
    inputs = [{"name": "tokens", "type": {"dtype": "int64", "shape": ["B", "T"]}}]
    symbols: dict[str, Any] = {
        "B": {"kind": "batch", "min": 1, "example": 8},
        "T": {"kind": "seq", "min": 1, "example": length, "max": length},
    }
    if given == "text":
        inputs.append({"name": "text", "type": {"dtype": "int64", "shape": ["B", "L"]}})
        symbols["L"] = {"kind": "seq", "min": 1, "example": INSTRUCTION, "max": INSTRUCTION}
    elif given:
        inputs.append({"name": "source", "type": {"dtype": "float32", "shape": ["B", 1, MELS, FRAMES]}})
    g = _Graph(name, description, inputs, symbols)
    x = g.add(
        "embed", "core.nn.Embedding@1", {"num_embeddings": TOKENS + 1, "embedding_dim": WIDTH}, {"x": "$in:tokens"}
    )
    x = g.add("places", "core.nn.PositionalEmbedding@1", {"max_len": length, "dim": WIDTH}, {"x": x})
    memory = {"memory": _read(g, given)} if given else {}
    params = {**PRE_NORM, "causal": True, "cross_attention": bool(given)}
    for i in range(1, LAYERS + 1):
        x = g.add(f"layer{i}", "core.attn.TransformerDecoderLayer@1", params, {"x": x, **memory})
    x = g.add("norm", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": x})
    return g.package(
        {"scores": g.add("head", "core.nn.Linear@1", {"in_features": WIDTH, "out_features": TOKENS + 1}, {"x": x})}
    )


def _read(g: _Graph, given: str) -> str:
    """Two encoder layers over the letters of a text, or over 40 ms slices of a recording."""
    if given == "text":
        y = g.add(
            "letters",
            "core.nn.Embedding@1",
            {"num_embeddings": VOCAB, "embedding_dim": WIDTH},
            {"x": "$in:text"},
            side=1,
        )
        length = INSTRUCTION
    else:
        slices = {"in_channels": 1, "out_channels": WIDTH, "kernel_size": [MELS, MOMENTS], "stride": [MELS, MOMENTS]}
        y = g.add("slices", "core.nn.Conv2d@1", slices, {"x": "$in:source"}, side=1)
        y = g.add("line_up", "core.tensor.Flatten@1", {"start_dim": 2}, {"x": y}, side=1)
        y = g.add("turn", "core.tensor.permute@1", {"dims": [0, 2, 1]}, {"x": y}, side=1)
        length = COLUMNS
    y = g.add("order", "core.nn.PositionalEmbedding@1", {"max_len": length, "dim": WIDTH}, {"x": y}, side=1)
    for i in (1, 2):
        y = g.add(f"read{i}", "core.attn.TransformerEncoderLayer@1", PRE_NORM, {"x": y}, side=1)
    return g.add("understood", "core.nn.LayerNorm@1", {"normalized_shape": WIDTH}, {"x": y}, side=1)


ONE_BY_ONE = "then this with *Token generation, one by one*"


def sound_token_writer() -> dict[str, Any]:
    return _writer(
        "sound_token_writer",
        f"Autoregressive sound (small): writes the {WAVE_TOKENS} tokens of a neural codec one after another, and the codec "
        f"plays them. Train the neural codec first, {ONE_BY_ONE}.",
        WAVE_TOKENS,
    )


def speech_writer() -> dict[str, Any]:
    return _writer(
        "speech_writer",
        "Text to speech (small): reads a text letter by letter and writes the tokens of the speech, looking back at the "
        f"text for every one. Train the sound tokenizer first, {ONE_BY_ONE} on records with a WAV file and its text.",
        SOUND_TOKENS,
        given="text",
    )


def music_writer() -> dict[str, Any]:
    return _writer(
        "music_writer",
        "Text to music (small): reads a description such as 'a slow rising flute' and writes the tokens of a tune. Train "
        f"the sound tokenizer on music first, {ONE_BY_ONE} on records with a WAV file and its description.",
        SOUND_TOKENS,
        given="text",
    )


def speech_translator() -> dict[str, Any]:
    return _writer(
        "speech_translator",
        "Speech to speech (small): listens to a recording and writes the tokens of another one, such as the same words in "
        f"another language. Train the sound tokenizer first, {ONE_BY_ONE} on records with two WAV files.",
        SOUND_TOKENS,
        given="source",
    )


def speech_templates() -> list[dict[str, Any]]:
    """Gallery entries (the fields of ``templates._templates``)."""
    writer = {"modality": "audio", "task_id": "token_autoregressive", "rank": 7}
    coder = {"modality": "audio", "task": "Tokenizer", "task_id": "tokenizer", "rank": 7}
    return [
        {
            "id": "neural_codec",
            "name": "Neural audio codec",
            **coder,
            "description": "Turns a waveform into tokens and back.",
            "package": neural_codec(),
        },
        {
            "id": "sound_token_writer",
            "name": "Autoregressive sound",
            **writer,
            "task": "Audio generation",
            "description": "Writes the tokens of a neural codec, as a language model writes words.",
            "package": sound_token_writer(),
        },
        {
            "id": "sound_tokenizer",
            "name": "Sound tokenizer",
            **coder,
            "description": "Turns spectrograms into tokens and back, for the generators of speech and music.",
            "package": sound_tokenizer(),
        },
        {
            "id": "speech_writer",
            "name": "Text to speech",
            **writer,
            "task": "Text to speech",
            "description": "Says a text.",
            "package": speech_writer(),
        },
        {
            "id": "music_writer",
            "name": "Text to music",
            **writer,
            "task": "Text to music",
            "description": "Plays the tune that a few words describe.",
            "package": music_writer(),
        },
        {
            "id": "speech_translator",
            "name": "Speech to speech",
            **writer,
            "task": "Speech to speech",
            "description": "Listens to a recording and says it in another language.",
            "package": speech_translator(),
        },
    ]
