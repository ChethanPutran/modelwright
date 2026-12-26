"""Evaluation and serving of graph language and text models (B6): perplexity, /generate, text /predict and int8."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
from backend.core.engines.ml.modalities.text.codec import load_codec
from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
from backend.core.engines.ml.optimization.graph_model import optimize_graph_model
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.serving.deploy import build_context, usage
from backend.core.engines.ml.training.programs import ProgramParams, run_program

from .test_graph_model_stages import _server
from .test_language_programs import _corpus, token_package
from .test_text_classification import _params as text_params
from .test_text_classification import _table, _template


def _train(tmp_path: Path, program: str = "language_modeling", **options: Any) -> dict[str, Any]:
    vocab = int(options.pop("vocab", 259))
    return run_program(
        ProgramParams(
            program=program,
            package=token_package(vocab=vocab, causal=program == "language_modeling"),
            dataset_path=str(_corpus(tmp_path)),
            output_dir=str(tmp_path / program),
            learning_rate=3e-3,
            batch_size=16,
            num_epochs=4,
            device="cpu",
            validation_split=0.2,
            options=options,
        )
    )


@pytest.fixture(scope="module")
def lm(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    tmp = tmp_path_factory.mktemp("lm")
    result = _train(tmp)
    return tmp, result


def test_evaluation_scores_the_held_out_windows_like_training(lm: tuple[Path, dict[str, Any]]) -> None:
    tmp, trained = lm
    result = evaluate_graph_model(trained["model_path"], str(tmp / "corpus.jsonl"))
    m = result["metrics"]
    assert result["split"] == "validation"
    assert m["perplexity"] == pytest.approx(trained["metrics"]["final_perplexity"], rel=1e-3)
    assert m["token_accuracy"] == pytest.approx(trained["metrics"]["final_token_accuracy"], abs=1e-6)
    assert m["evaluated_tokens"] > 0
    assert result["samples"] and {"prompt", "completion"} <= result["samples"][0].keys()
    assert headline(result).startswith("perplexity ")


def test_generation_is_greedy_at_temperature_zero_and_seeded_otherwise(lm: tuple[Path, dict[str, Any]]) -> None:
    gm = graph_runtime.load(lm[1]["model_path"])
    greedy = gm.generate("the cat", max_new_tokens=12, temperature=0)
    assert greedy == gm.generate("the cat", max_new_tokens=12, temperature=0)
    assert greedy["tokens"] <= 12 and greedy["text"] == "the cat" + greedy["completion"]
    assert gm.generate("the cat", 12, temperature=1.0, top_k=1) == greedy
    one = gm.generate("the cat", 12, temperature=1.5, seed=3)
    assert one == gm.generate("the cat", 12, temperature=1.5, seed=3)


def test_an_int8_language_model_still_generates_and_evaluates(lm: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    tmp, trained = lm
    optimized = optimize_graph_model(trained["model_path"], tmp_path / "q", "quantization")
    gm = graph_runtime.load(optimized["model_path"])
    assert gm.info["format"] == "quantized_state_dict"
    assert gm.generate("the dog", 8, temperature=0)["tokens"] <= 8
    result = evaluate_graph_model(optimized["model_path"], str(tmp / "corpus.jsonl"))
    assert result["optimization"] == "quantized_state_dict" and result["metrics"]["perplexity"] > 1


def test_the_graph_server_generates(
    lm: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = lm[1]["model_path"]
    ctx = build_context(model, tmp_path / "ctx")
    assert "tokenizers" not in (ctx / "Dockerfile").read_text()  # bytes need no tokenizer library
    client = _server(ctx, monkeypatch)
    info = client.get("/info").json()
    assert info["endpoints"] == ["/generate"] and info["input"] == "language_model" and info["block_size"] == 16
    out = client.post("/generate", json={"prompt": "the cat", "max_new_tokens": 5, "temperature": 0}).json()
    assert out["tokens"] <= 5 and out["text"].startswith("the cat")
    assert client.post("/predict", json={"texts": ["x"]}).status_code == 400
    assert client.post("/generate", json={"prompt": "x", "max_new_tokens": 0}).status_code == 422
    assert "Once upon a time" in usage("http://localhost:9000", model)["generate"]


def test_masked_models_evaluate_without_samples(tmp_path: Path) -> None:
    trained = _train(tmp_path, "masked_language_modeling")
    result = evaluate_graph_model(trained["model_path"], str(tmp_path / "corpus.jsonl"))
    assert result["split"] == "validation" and result["samples"] == []
    assert result["metrics"]["perplexity"] == pytest.approx(trained["metrics"]["final_perplexity"], rel=1e-3)
    with pytest.raises(graph_runtime.GraphInputError, match="causal"):
        graph_runtime.load(trained["model_path"]).generate("x")


def test_runtime_codec_encodes_like_training(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    train_tokenizer(str(corpus), tmp_path / "tok", tokenizer_type="wordpiece", vocab_size=120, min_frequency=1)
    (tmp_path / "model").mkdir()
    import shutil

    shutil.copytree(tmp_path / "tok", tmp_path / "model" / "tokenizer")
    text = "The cat sat on the log, said the dog."
    for saved, training in (("bytes", load_codec("")), ("tokenizer", load_codec(tmp_path / "tok"))):
        runtime = graph_runtime.TextCodec(tmp_path / "model", saved)
        assert runtime.encode(text) == training.encode(text)
        assert runtime.decode(runtime.encode(text)) == training.decode(training.encode(text))


def test_a_text_classifier_serves_texts_and_ships_its_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.model_studio.trainer import train_graph

    data = _table(tmp_path)
    train_tokenizer(str(data), tmp_path / "tok", tokenizer_type="wordpiece", vocab_size=200, min_frequency=1)
    trained = train_graph(text_params(tmp_path, _template(), data, num_epochs=6, tokenizer_path=str(tmp_path / "tok")))
    model = Path(trained["model_path"])
    assert json.loads((model / "spec.json").read_text())["text"]["tokenizer"] == "tokenizer"
    evaluated = evaluate_graph_model(str(model), str(data))
    assert evaluated["metrics"]["accuracy"] >= 0.8
    optimized = optimize_graph_model(str(model), tmp_path / "q", "quantization")["model_path"]
    assert (Path(optimized) / "tokenizer" / "tokenizer.json").is_file()
    ctx = build_context(optimized, tmp_path / "ctx")
    assert "tokenizers==" in (ctx / "Dockerfile").read_text()
    client = _server(ctx, monkeypatch)
    assert client.get("/info").json()["endpoints"] == ["/predict"]
    preds = client.post("/predict", json={"texts": ["a great and lovely film", "an awful and poor film"]}).json()
    assert [p["label"] for p in preds["predictions"]] == ["pos", "neg"]
    assert client.post("/predict", json={"texts": []}).status_code == 400
    assert "texts" in usage("http://localhost:9000", optimized)["predict"]
