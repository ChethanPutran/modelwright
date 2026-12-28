"""Language-model programs (B3, B4): next-token and masked training of token graphs on a local corpus, no downloads."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from backend.core.engines.ml.modalities.text.codec import ByteCodec, codec_of_model
from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
from backend.core.engines.ml.modalities.text.windows import mask_tokens
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.language import LanguageModelError

VOCAB = ByteCodec().vocab_size
TEXT = "the cat sat on the mat. the dog sat on the log. " * 3


def _corpus(tmp_path: Path, lines: int = 40) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps({"text": TEXT}) + "\n" for _ in range(lines)))
    return path


def token_package(
    vocab: int = VOCAB,
    causal: bool = True,
    width: int = 32,
    steps: Any = "T",
    max_len: int = 32,
    moe: bool = False,
    input_dtype: str = "int64",
    symbols: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Embedding → positions → one Transformer layer → LayerNorm → head tied to the embedding (MoE optional)."""
    nodes: list[dict[str, Any]] = [
        {"id": "embed", "op": "core.nn.Embedding", "params": {"num_embeddings": vocab, "embedding_dim": width}},
        {"id": "pos", "op": "core.nn.PositionalEmbedding", "params": {"max_len": max_len, "dim": width}},
        {
            "id": "block",
            "op": "core.attn.TransformerDecoderLayer",
            "params": {"d_model": width, "nhead": 4, "dim_feedforward": 64, "dropout": 0.0, "causal": causal},
        },
        {"id": "norm", "op": "core.nn.LayerNorm", "params": {"normalized_shape": width}},
        {
            "id": "head",
            "op": "core.nn.Linear",
            "params": {"in_features": width, "out_features": vocab, "bias": False},
            "shares": "embed",
        },
    ]
    edges = [
        {"src": "$in:ids", "dst": "embed:x"},
        {"src": "embed:out", "dst": "pos:x"},
        {"src": "pos:out", "dst": "block:x"},
        {"src": "block:out", "dst": "norm:x"},
        {"src": "norm:out", "dst": "head:x"},
        {"src": "head:out", "dst": "$out:logits"},
    ]
    outputs = [{"name": "logits"}]
    if moe:
        nodes.insert(3, {"id": "moe", "op": "pack.moe.MixtureOfExperts", "params": {"dim": width, "hidden": 32}})
        edges[2:4] = [
            {"src": "pos:out", "dst": "block:x"},
            {"src": "block:out", "dst": "moe:x"},
            {"src": "moe:out", "dst": "norm:x"},
            {"src": "moe:aux_loss", "dst": "$out:aux"},
        ]
        outputs.append({"name": "aux"})
    return {
        "name": "tiny_lm",
        "symbols": symbols or {"B": {"example": 4}, "T": {"example": 16, "max": 16}},
        "submodels": {"model": {"definition": "Model"}},
        "definitions": {
            "Model": {
                "inputs": [{"name": "ids", "type": {"dtype": input_dtype, "shape": ["B", steps]}}],
                "outputs": outputs,
                "nodes": nodes,
                "edges": edges,
            }
        },
    }


def _params(tmp_path: Path, program: str, package: dict[str, Any], **kw: Any) -> ProgramParams:
    base: dict[str, Any] = {
        "program": program,
        "package": package,
        "dataset_path": str(_corpus(tmp_path)),
        "output_dir": str(tmp_path / "out"),
        "learning_rate": 3e-3,
        "batch_size": 16,
        "num_epochs": 4,
        "device": "cpu",
        "validation_split": 0.2,
    }
    return ProgramParams(**{**base, **kw})


def test_language_modeling_learns_the_corpus_and_keeps_the_codec(tmp_path: Path) -> None:
    result = run_program(_params(tmp_path, "language_modeling", token_package()))
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"] * 0.7
    final = result["metrics"]
    assert final["final_perplexity"] == pytest.approx(math.exp(final["final_loss"]), rel=1e-4)
    assert 0 < final["final_token_accuracy"] <= 1
    assert result["block_size"] == 16
    assert result["tokenizer"] == "bytes"
    out = Path(result["model_path"])
    spec = json.loads((out / "spec.json").read_text())
    assert spec["kind"] == "language_model"
    assert spec["eos_id"] == ByteCodec().eos_id
    assert isinstance(codec_of_model(out, spec), ByteCodec)
    assert sorted(p.name for p in out.iterdir()) >= [
        "graph.json",
        "metrics.json",
        "model.py",
        "spec.json",
        "weights.safetensors",
    ]


def test_moe_load_balancing_loss_is_added(tmp_path: Path) -> None:
    result = run_program(_params(tmp_path, "language_modeling", token_package(moe=True), num_epochs=2))
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]


def test_masked_language_modeling_learns(tmp_path: Path) -> None:
    result = run_program(
        _params(
            tmp_path, "masked_language_modeling", token_package(causal=False), num_epochs=6, options={"mask_rate": 0.3}
        )
    )
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert json.loads((Path(result["model_path"]) / "spec.json").read_text())["kind"] == "masked_language_model"


def test_bert_masking_follows_the_80_10_10_rule() -> None:
    codec = ByteCodec()
    ids = torch.randint(0, 256, (200, 500))
    ids[:, 0] = codec.eos_id  # special: never picked
    inputs, labels = mask_tokens(ids, codec, torch.Generator().manual_seed(0))
    picked = labels != -100
    assert picked.float().mean().item() == pytest.approx(0.15, abs=0.01)
    assert not picked[:, 0].any()
    masked = (inputs == codec.mask_id) & picked
    kept = (inputs == ids) & picked
    assert (masked.sum() / picked.sum()).item() == pytest.approx(0.8, abs=0.02)
    assert (kept.sum() / picked.sum()).item() == pytest.approx(0.1 + 0.1 / codec.vocab_size, abs=0.02)
    assert torch.equal(labels[picked], ids[picked])
    assert torch.equal(inputs[~picked], ids[~picked])


def test_a_batch_always_has_one_scored_token() -> None:
    codec = ByteCodec()
    _, labels = mask_tokens(torch.tensor([[65, 66]]), codec, torch.Generator().manual_seed(0), rate=0.0)
    assert (labels != -100).sum() == 1


def test_a_trained_tokenizer_is_used_and_kept(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    train_tokenizer(str(corpus), tmp_path / "tok", tokenizer_type="wordpiece", vocab_size=120, min_frequency=1)
    package = token_package(vocab=128, causal=False)
    result = run_program(
        _params(
            tmp_path,
            "masked_language_modeling",
            package,
            num_epochs=1,
            options={"tokenizer_path": str(tmp_path / "tok")},
        )
    )
    out = Path(result["model_path"])
    spec = json.loads((out / "spec.json").read_text())
    assert spec["tokenizer"] == "tokenizer"
    assert (out / "tokenizer" / "tokenizer.json").is_file()
    codec = codec_of_model(out, spec)
    assert codec.decode(codec.encode("the cat")) == "the cat"


@pytest.mark.parametrize(
    ("package", "options", "message"),
    [
        (token_package(input_dtype="float32"), {}, "int64 token ids"),
        (token_package(vocab=100), {}, "the logits have 100"),
        (token_package(), {"block_size": 20}, "allows at most 16"),
        (token_package(symbols={"B": {"example": 4}, "T": {"example": 16}}), {}, "Set block_size"),
        (token_package(steps=16), {"block_size": 8}, "exactly 16 tokens"),
    ],
)
def test_graphs_that_do_not_fit_are_refused(
    tmp_path: Path, package: dict[str, Any], options: dict[str, Any], message: str
) -> None:
    if "float32" in json.dumps(package):  # an Embedding refuses float ids: project float features instead
        package["definitions"]["Model"]["nodes"][0] = {
            "id": "embed",
            "op": "core.nn.Linear",
            "params": {"in_features": 16, "out_features": 32},
        }
        package["definitions"]["Model"]["nodes"][-1].pop("shares")
        package["definitions"]["Model"]["inputs"][0]["type"]["shape"] = ["B", "T", 16]
    with pytest.raises(LanguageModelError, match=message):
        run_program(_params(tmp_path, "language_modeling", package, options=options))


def test_masked_modeling_needs_a_mask_token(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    train_tokenizer(str(corpus), tmp_path / "bpe", tokenizer_type="bpe", vocab_size=300, min_frequency=1)
    with pytest.raises(LanguageModelError, match="mask token"):
        run_program(
            _params(
                tmp_path,
                "masked_language_modeling",
                token_package(vocab=320, causal=False),
                options={"tokenizer_path": str(tmp_path / "bpe")},
            )
        )


def test_a_typed_tokenizer_path_must_be_an_allowed_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from backend.core.features.stages import training
    from backend.core.pipeline.engine.artifact_resolver import ArtifactResolutionError
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "INPUT_PATH_CHECK", True)
    with pytest.raises(ArtifactResolutionError):
        training._program_options(
            SimpleNamespace(
                graph_task="language_modeling",
                latent_space=False,
                program_options="tokenizer_path=/etc",
                tokenizer_path="",
            )
        )
    wired = training._program_options(
        SimpleNamespace(
            graph_task="language_modeling", latent_space=False, program_options="block_size=8", tokenizer_path="/var/x"
        )
    )
    assert wired == {"block_size": 8, "tokenizer_path": "/var/x"}
