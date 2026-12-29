"""The seq2seq program (C2): an encoder-decoder graph on (source, target) pairs with teacher forcing, BLEU and exact
match, and the runtime's encoding and greedy decoding it shares with evaluation and serving."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from first_party_plugins import use

from backend.core.engines.ml.modalities.text.codec import ByteCodec
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.seq2seq_program import Seq2SeqError

PAIRS = {
    "the cat": "le chat est ici",
    "a dog": "un chien est la",
    "red car": "une voiture rouge ici",
    "big house": "une grande maison la",
}
VOCAB, WIDTH = 259, 32


def _node(node_id: str, op: str, **params: Any) -> dict[str, Any]:
    return {"id": node_id, "uid": node_id, "op": op, "params": params}


def seq2seq_package(source_length: int = 16, target_length: int = 24) -> dict[str, Any]:
    """Source and decoder token embeddings with learned positions, one encoder layer, one causal decoder layer with
    cross-attention to the encoder's output, and a vocabulary head."""
    layer = {"nhead": 4, "dim_feedforward": 64, "dropout": 0.0}
    nodes = [
        _node("src_embed", "core.nn.Embedding@1", num_embeddings=VOCAB, embedding_dim=WIDTH),
        _node("src_pos", "core.nn.PositionalEmbedding@1", max_len=source_length, dim=WIDTH),
        _node("encoder", "core.attn.TransformerEncoderLayer@1", d_model=WIDTH, **layer),
        _node("tgt_embed", "core.nn.Embedding@1", num_embeddings=VOCAB, embedding_dim=WIDTH),
        _node("tgt_pos", "core.nn.PositionalEmbedding@1", max_len=target_length, dim=WIDTH),
        _node("decoder", "core.attn.TransformerDecoderLayer@1", d_model=WIDTH, cross_attention=True, **layer),
        _node("head", "core.nn.Linear@1", in_features=WIDTH, out_features=VOCAB),
    ]
    edges = [
        ("$in:source", "src_embed:x"),
        ("src_embed:out", "src_pos:x"),
        ("src_pos:out", "encoder:x"),
        ("$in:target_in", "tgt_embed:x"),
        ("tgt_embed:out", "tgt_pos:x"),
        ("tgt_pos:out", "decoder:x"),
        ("encoder:out", "decoder:memory"),
        ("decoder:out", "head:x"),
        ("head:out", "$out:logits"),
    ]
    return {
        "mgir_version": "0.1.0",
        "kind": "model_package",
        "name": "tiny_seq2seq",
        "symbols": {
            "B": {"kind": "batch", "min": 1, "example": 8},
            "S": {"kind": "seq", "min": 1, "example": source_length, "max": source_length},
            "T": {"kind": "seq", "min": 1, "example": target_length, "max": target_length},
        },
        "definitions": {
            "Model": {
                "inputs": [
                    {"name": "source", "type": {"dtype": "int64", "shape": ["B", "S"]}},
                    {"name": "target_in", "type": {"dtype": "int64", "shape": ["B", "T"]}},
                ],
                "outputs": [{"name": "logits"}],
                "nodes": nodes,
                "edges": [{"src": s, "dst": d} for s, d in edges],
            }
        },
        "submodels": {"model": {"definition": "Model"}},
    }


def pairs_file(path: Path, repeats: int = 10, source: str = "source", target: str = "target") -> Path:
    rows = [{source: s, target: t} for _ in range(repeats) for s, t in PAIRS.items()]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def train_seq2seq(tmp_path: Path, package: dict[str, Any] | None = None, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program="seq2seq",
            package=package or seq2seq_package(),
            dataset_path=str(options.pop("data", None) or pairs_file(tmp_path / "pairs.jsonl")),
            output_dir=str(tmp_path / "model"),
            learning_rate=3e-3,
            batch_size=8,
            num_epochs=int(options.pop("epochs", 30)),
            device="cpu",
            validation_split=0.1,
            options=options,
        )
    )


def test_seq2seq_learns_the_pairs_and_reports_bleu_and_exact_match(tmp_path: Path) -> None:
    result = train_seq2seq(tmp_path)
    m = result["metrics"]
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"] / 4
    assert m["val_exact_match"] == 1.0 and m["val_bleu"] > 0.99, m
    assert m["val_perplexity"] < 1.5 and 0 <= m["val_token_accuracy"] <= 1
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert spec["kind"] == "seq2seq" and spec["tokenizer"] == "bytes"
    assert (spec["target_length"], spec["fixed_target_length"]) == (24, False)
    [source] = spec["inputs"]
    assert (source["field"], source["encoding"], source["shape"], source["pad_id"]) == ("source", "text", [16], 258)


def test_teacher_forcing_shifts_the_target_and_ignores_padding() -> None:
    codec = ByteCodec()
    spec = {"source_length": 4, "target_length": 5, "start_id": 258, "eos_id": 256, "pad_id": 258}
    [src] = graph_runtime.source_arrays(codec, [{"source": "abcdef"}], spec)  # a spec saved before `inputs` existed
    assert src.tolist() == [[97, 98, 99, 100]]  # truncated to S
    dec, labels = graph_runtime.target_arrays(codec, ["xy"], spec)
    assert dec.tolist() == [[258, 120, 121, 256, 258]]  # start, the target, end of text, padding
    assert labels.tolist() == [[120, 121, 256, -100, -100]]  # the next token at each position; padding not scored
    dec, labels = graph_runtime.target_arrays(codec, ["vwxyz"], spec)
    assert dec.tolist() == [[258, 118, 119, 120, 121]] and labels.tolist() == [[118, 119, 120, 121, 122]]


def test_greedy_decoding_stops_at_end_of_text() -> None:
    import torch

    spec = {"target_length": 6, "start_id": 9, "eos_id": 2, "pad_id": 9}
    script = [5, 6, 2, 7]  # the toy model emits these in turn, whatever it sees

    def model(src: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(src.shape[0], dec.shape[1], 10)
        for i in range(dec.shape[1]):
            logits[:, i, script[min(i, len(script) - 1)]] = 1.0
        return logits

    assert graph_runtime.greedy_decode(model, [torch.zeros(2, 3, dtype=torch.long)], spec) == [[5, 6], [5, 6]]
    assert graph_runtime.greedy_decode(model, [torch.zeros(1, 3, dtype=torch.long)], spec, max_new_tokens=1) == [[5]]


def test_fields_options_and_bad_graphs(tmp_path: Path) -> None:
    data = pairs_file(tmp_path / "p.jsonl", repeats=2, source="en", target="fr")
    result = train_seq2seq(tmp_path, data=data, epochs=1, source_field="en", target_field="fr")
    assert np.isfinite(result["metrics"]["val_loss"])
    with pytest.raises(Seq2SeqError, match="No records with 'source' and 'target'"):
        train_seq2seq(tmp_path, data=data, epochs=1)
    small = seq2seq_package()
    small["definitions"]["Model"]["nodes"][-1]["params"]["out_features"] = 100
    with pytest.raises(Seq2SeqError, match="at least 259"):
        train_seq2seq(tmp_path, small, epochs=1)
    one_input = seq2seq_package()
    one_input["definitions"]["Model"]["inputs"].pop()
    with pytest.raises(Seq2SeqError):  # the decoder input is gone, so its embedding is unconnected
        train_seq2seq(tmp_path, one_input, epochs=1)


def test_a_seq2seq_model_is_evaluated_served_and_encodes_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
    from backend.core.engines.ml.optimization.graph_model import optimize_graph_model
    from backend.core.engines.ml.serving.deploy import build_context, usage

    from .test_graph_model_stages import _server

    data = pairs_file(tmp_path / "pairs.jsonl")
    train_seq2seq(tmp_path, data=data)
    model = str(tmp_path / "model")
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert spec["encoder_modules"] == ["src_embed", "src_pos", "encoder"]

    result = evaluate_graph_model(model, str(data))
    assert result["split"] == "validation" and result["metrics"]["exact_match"] == 1.0
    assert result["samples"][0]["output"] == result["samples"][0]["target"]
    assert headline(result).startswith("BLEU 1.0, exact match 1.0")

    # Decoding runs the encoder layers once per text, the decoder once per generated token.
    gm = graph_runtime.load(model)
    calls = {"encoder": 0, "decoder": 0}  # the encoder's own attention counts the times it really computes
    layers = {"encoder": gm.model.encoder.self_attn, "decoder": gm.model.decoder}
    for name, layer in layers.items():
        layer.register_forward_hook(lambda m, i, o, n=name: calls.__setitem__(n, calls[n] + 1))
    out = gm.translate(["the cat"])[0]
    assert out["output"] == "le chat est ici"
    assert calls == {"encoder": 1, "decoder": out["tokens"] + 1}  # the last step predicts end of text
    assert gm.translate(["a dog"])[0]["output"] == "un chien est la"  # the cache does not outlive a call

    quantized = optimize_graph_model(model, tmp_path / "q", "quantization")["model_path"]
    assert graph_runtime.load(quantized).translate(["red car"])[0]["output"] == "une voiture rouge ici"

    assert '"prompt"' in usage("http://localhost:9000", model)["generate"]
    client = _server(build_context(model, tmp_path / "ctx"), monkeypatch)
    assert client.get("/info").json()["endpoints"] == ["/generate"]
    response = client.post("/generate", json={"prompt": "big house"})
    assert response.status_code == 200, response.text
    assert response.json()["completion"] == "une grande maison la" and response.json()["decoding"] == "greedy"
    assert client.post("/predict", json={"texts": ["x"]}).status_code == 400


# ---- pictures as the source ------------------------------------------------------------------------------------------

COLOURS = {"red": (220, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 220)}
SIDE = 16


def captioner_package(question: bool = False) -> dict[str, Any]:
    """The tiny encoder-decoder with a picture (four patches) as its source; with ``question``, a text beside it."""
    package = seq2seq_package(target_length=12)
    model = package["definitions"]["Model"]
    model["nodes"][0] = _node("patches", "pack.vision.PatchEmbedding@1", in_channels=3, embed_dim=WIDTH, patch_size=8)
    model["nodes"][1]["params"]["max_len"] = 4
    edges = {(e["src"], e["dst"]) for e in model["edges"]}
    edges -= {("$in:source", "src_embed:x"), ("src_embed:out", "src_pos:x")}
    edges |= {("$in:image", "patches:x"), ("patches:out", "src_pos:x")}
    model["inputs"][0] = {"name": "image", "type": {"dtype": "float32", "shape": ["B", 3, SIDE, SIDE]}}
    del package["symbols"]["S"]
    if question:
        model["inputs"].insert(1, {"name": "question", "type": {"dtype": "int64", "shape": ["B", 8]}})
        model["nodes"] += [
            _node("ask", "core.nn.Embedding@1", num_embeddings=VOCAB, embedding_dim=WIDTH),
            _node("both", "core.math.concat@1", dim=1),
        ]
        edges -= {("encoder:out", "decoder:memory")}
        edges |= {("$in:question", "ask:x"), ("encoder:out", "both:a"), ("ask:out", "both:b"), ("both:out", "decoder:memory")}
    model["edges"] = [{"src": s, "dst": d} for s, d in sorted(edges)]
    return package


def pictures(root: Path, questions: bool = False) -> Path:
    from PIL import Image

    root.mkdir()
    rows = []
    for i, (name, colour) in enumerate(list(COLOURS.items()) * 12):
        Image.new("RGB", (SIDE, SIDE), colour).save(root / f"{i}.png")
        if questions:
            kind = "colour?" if i % 2 else "shape?"
            rows.append({"image": f"{i}.png", "question": kind, "caption": name if i % 2 else "square"})
        else:
            rows.append({"image": f"{i}.png", "caption": f"it is {name}"})
    (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return root


def test_a_picture_becomes_a_caption_in_training_evaluation_and_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.ml.serving.deploy import build_context, usage

    from .test_graph_model_stages import _server

    data = pictures(tmp_path / "data")
    result = train_seq2seq(tmp_path, captioner_package(), data=data, target_field="caption", epochs=25)
    assert result["metrics"]["val_exact_match"] == 1.0
    model = str(tmp_path / "model")
    spec = json.loads((tmp_path / "model" / "spec.json").read_text())
    assert [(i["field"], i["encoding"]) for i in spec["inputs"]] == [("image", "image")]
    assert spec["encoder_modules"] == ["patches", "src_pos", "encoder"]

    report = evaluate_graph_model(model, str(data))
    assert report["split"] == "validation" and report["metrics"]["exact_match"] == 1.0
    sample = report["samples"][0]
    assert sample["image"].endswith(".png") and sample["output"] == sample["target"] and "source" not in sample

    assert '"record": {"image"' in usage("http://localhost:9000", model)["generate"]
    client = _server(build_context(model, tmp_path / "ctx"), monkeypatch)
    [field] = client.get("/info").json()["fields"]
    assert field["encoding"] == "image" and field["shape"] == [3, SIDE, SIDE]
    picture = base64.b64encode((data / "2.png").read_bytes()).decode()
    answer = client.post("/generate", json={"record": {"image": picture}})
    assert answer.status_code == 200 and answer.json()["completion"] == "it is blue", answer.text
    assert client.post("/generate", json={"prompt": "a text"}).status_code == 400  # it needs a picture
    assert client.post("/generate", json={"record": {"image": "not a picture"}}).status_code == 400


def test_a_picture_and_a_question_are_answered_together(tmp_path: Path) -> None:
    data = pictures(tmp_path / "data", questions=True)
    result = train_seq2seq(tmp_path, captioner_package(question=True), data=data, target_field="caption", epochs=40)
    assert result["metrics"]["val_exact_match"] == 1.0
    gm = graph_runtime.load(str(tmp_path / "model"))
    from backend.core.engines.ml.runtime.records import image_opener

    asked = [{"image": "1.png", "question": q} for q in ("colour?", "shape?")]
    assert [a["output"] for a in gm.answer(asked, image_opener(data))] == ["green", "square"]
    assert len(gm.example_input(2)) == 3  # both sources and the decoder ids
    with pytest.raises(graph_runtime.GraphInputError, match="one text source"):
        gm.translate(["colour?"])


def test_a_missing_picture_is_named(tmp_path: Path) -> None:
    data = pictures(tmp_path / "data")
    (data / "3.png").unlink()
    with pytest.raises(Seq2SeqError, match=r"3\.png"):
        train_seq2seq(tmp_path, captioner_package(), data=data, target_field="caption", epochs=1)


# ---- clips as the source ---------------------------------------------------------------------------------------------


def test_questions_about_a_clip_need_its_order_and_serve_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import zipfile

    from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model
    from backend.core.engines.ml.modalities.video.frames import read_frames
    from backend.core.engines.ml.serving.deploy import build_context, usage
    use("modelwright-video")
    from modelwright_video.data_balls import captioned_clips_zip

    from .test_graph_model_stages import _server

    package = captioner_package(question=True)
    model = package["definitions"]["Model"]
    model["inputs"][0] = {"name": "video", "type": {"dtype": "float32", "shape": ["B", 3, 4, SIDE, SIDE]}}
    cut = {"kernel_size": 8, "stride": 8, "kernel_size_time": 2, "stride_time": 2}
    model["nodes"][0] = _node("cubes", "core.nn.Conv3d@1", in_channels=3, out_channels=WIDTH, **cut)
    model["nodes"][1]["params"]["max_len"] = 8
    model["nodes"] += [
        _node("line_up", "core.tensor.Flatten@1", start_dim=2),
        _node("tokens", "core.tensor.permute@1", dims=[0, 2, 1]),
    ]
    model["edges"] = [e for e in model["edges"] if "patches" not in e["src"] + e["dst"]]
    chain = ["$in:video", "cubes:x", "cubes:out", "line_up:x", "line_up:out", "tokens:x", "tokens:out", "src_pos:x"]
    model["edges"] += [{"src": a, "dst": b} for a, b in zip(chain[::2], chain[1::2], strict=True)]

    data = tmp_path / "clips"
    zipfile.ZipFile(io.BytesIO(captioned_clips_zip()[1])).extractall(data)
    rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()]
    for row in rows:  # "A red ball moves left." -> which way? left
        row["question"], row["caption"] = "way?", row["caption"].split()[-1].strip(".")
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = train_seq2seq(tmp_path, package, data=data, target_field="caption", epochs=60)
    assert result["metrics"]["train_loss"] < 0.1
    out = tmp_path / "model"
    spec = json.loads((out / "spec.json").read_text())
    assert [i["encoding"] for i in spec["inputs"]] == ["clip", "text"]

    report = evaluate_graph_model(str(out), str(data))
    assert report["samples"][0]["image"].endswith(".mp4") and report["samples"][0]["prompt"] == "way?"

    assert '"video": ["<base64 frame>"' in usage("http://localhost:9000", str(out))["generate"]
    client = _server(build_context(str(out), tmp_path / "ctx"), monkeypatch)
    gm = graph_runtime.load(str(out))
    frames = []
    for image in read_frames(data / rows[0]["video"], 4):
        png = io.BytesIO()
        image.save(png, format="PNG")
        frames.append(base64.b64encode(png.getvalue()).decode())
    answer = client.post("/generate", json={"record": {"video": frames, "question": "way?"}})
    assert answer.status_code == 200, answer.text
    from backend.core.engines.ml.runtime.records import image_opener

    assert answer.json()["completion"] == gm.answer([rows[0]], image_opener(data))[0]["output"]
    for wrong in (frames[0], [], ["not a picture"]):
        assert client.post("/generate", json={"record": {"video": wrong, "question": "way?"}}).status_code == 400
