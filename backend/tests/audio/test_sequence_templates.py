"""Sequences from sound: speech recognition with a decoder and with CTC (training, evaluation, serving a WAV file), and
melodies written as text."""

from __future__ import annotations

import base64
import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from first_party_plugins import registered, use
from model_studio.test_graph_model_stages import _server

from backend.core.engines.ml.evaluation.graph_model import evaluate_graph_model, headline
from backend.core.engines.ml.evaluation.seq2seq import ctc_loss, error_rate
from backend.core.engines.ml.modalities.data import DataError
from backend.core.engines.ml.optimization.graph_model import optimize_graph_model
from backend.core.engines.ml.runtime import graph_runtime
from backend.core.engines.ml.serving.deploy import AUDIO_MEL_FILE, build_context, usage
from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.codegen import generate
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.validator import analyze

use("modelwright-audio")
from modelwright_audio import data_scores, data_speech
from modelwright_audio.data_sounds import wav_bytes
from modelwright_audio.templates_sequences import MOMENTS, VOCAB, sequence_templates


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-audio"):
        yield


BLANK = VOCAB


def _template(name: str) -> dict[str, Any]:
    template = get_template(name)
    assert template is not None
    return copy.deepcopy(template["package"])


@pytest.fixture(scope="module")
def recordings(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three digits, eight times each."""
    folder = tmp_path_factory.mktemp("speech")
    (folder / "audio").mkdir()
    words = ["one", "six", "nine"] * 8
    said = [data_speech.Utterance([w], data_speech.ENGLISH, 100 + 3 * i) for i, w in enumerate(words)]
    rows = []
    for i, recording in enumerate(data_speech.speak(said, np.random.default_rng(0))):
        (folder / "audio" / f"{i}.wav").write_bytes(wav_bytes(recording))
        rows.append({"audio": f"audio/{i}.wav", "transcript": words[i]})
    (folder / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return folder


def _train(program: str, name: str, data: Path, out: Path, epochs: int = 1, **options: Any) -> dict[str, Any]:
    return run_program(
        ProgramParams(
            program=program,
            package=_template(name),
            dataset_path=str(data),
            output_dir=str(out),
            device="cpu",
            batch_size=6,
            num_epochs=epochs,
            learning_rate=1e-3,
            validation_split=0.25,
            options=options,
        )
    )


@pytest.mark.parametrize("name", [t["id"] for t in sequence_templates()])
def test_templates_validate_count_their_weights_and_train_all_of_them(name: str) -> None:
    a = analyze(ModelPackage.model_validate(_template(name)))
    assert not a.errors, [d.message for d in a.errors]
    scope: dict[str, Any] = {"__name__": "generated"}
    exec(compile(generate(a)["files"]["model.py"], "<model>", "exec"), scope)  # code the platform generated
    model = scope["build_model"]()
    assert sum(p.numel() for p in model.parameters()) == sum(a.param_counts.values())
    text = torch.randint(0, VOCAB, (2, 9))
    inputs = {"score_writer": [text], "speech_ctc": [torch.randn(2, 1, 64, 128)]}.get(
        name, [torch.randn(2, 1, 64, 128), text]
    )
    out = model(*inputs)
    assert out.shape == ((2, MOMENTS, VOCAB + 1) if name == "speech_ctc" else (2, 9, VOCAB))
    out.square().mean().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_error_rates_count_insertions_deletions_and_swaps() -> None:
    assert error_rate([["one", "two"]], [["one", "two"]]) == 0
    assert error_rate([["one", "two"]], [["one"]]) == 0.5
    assert error_rate([["one", "two"]], [["one", "six", "two"]]) == 0.5
    assert error_rate(["seven", ""], ["eleven", ""]) == pytest.approx(2 / 5)
    assert error_rate([[]], [["one"]]) == 1  # nothing was said


def test_ctc_joins_repeats_drops_blanks_and_ignores_padding() -> None:
    moments = [7, 7, BLANK, 7, 3, 3, BLANK, BLANK]
    logits = torch.full((1, len(moments), VOCAB + 1), -20.0)
    logits[0, range(len(moments)), moments] = 20.0
    spec = {"decoding": graph_runtime.CTC, "blank_id": BLANK, "target_length": 8}
    assert graph_runtime.greedy_decode(lambda x: logits, [torch.zeros(1, 1)], spec) == [[7, 7, 3]]
    assert graph_runtime.greedy_decode(lambda x: logits, [torch.zeros(1, 1)], spec, 2) == [[7, 7]]
    padded = torch.tensor([[7, 7, 3, graph_runtime.IGNORE_LABEL]])
    right = ctc_loss(logits, padded, BLANK)
    assert right < 0.1 < 10 < ctc_loss(logits, torch.tensor([[7, 3, 3, 3]]), BLANK)


@pytest.mark.parametrize(("program", "name"), [("seq2seq", "speech_recognizer"), ("ctc", "speech_ctc")])
def test_speech_is_learnt_evaluated_and_served(
    recordings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str, name: str
) -> None:
    out = tmp_path / "model"
    result = _train(
        program, name, recordings, out, epochs=25 if program == "seq2seq" else 70, target_field="transcript"
    )
    assert result["metrics"]["val_wer"] <= 0.2, result["metrics"]
    assert ("val_perplexity" in result["metrics"]) == (program == "seq2seq")

    report = evaluate_graph_model(str(out), str(recordings))
    assert report["split"] == "validation" and report["metrics"]["wer"] == pytest.approx(
        result["metrics"]["val_wer"], abs=1e-4
    )
    assert headline(report).startswith("word error rate")
    assert report["metrics"]["cer"] <= report["metrics"]["wer"] + 0.2

    quantized = optimize_graph_model(str(out), tmp_path / "q", "quantization")["model_path"]
    assert graph_runtime.load(quantized).example_input() is not None

    context = build_context(str(out), tmp_path / "ctx")
    assert (context / AUDIO_MEL_FILE).is_file() and "scipy==" in (context / "Dockerfile").read_text()
    assert "<base64 WAV>" in usage("http://localhost:9000", str(out))["generate"]
    client = _server(context, monkeypatch)
    wav = base64.b64encode((recordings / "audio" / "1.wav").read_bytes()).decode()
    answer = client.post("/generate", json={"record": {"audio": wav}})
    assert answer.status_code == 200, answer.text
    assert answer.json()["completion"] == "six"
    bad = client.post("/generate", json={"record": {"audio": base64.b64encode(b"no sound").decode()}})
    assert bad.status_code == 400 and "WAV" in bad.json()["detail"]


def test_what_ctc_cannot_learn_is_explained(recordings: Path, tmp_path: Path) -> None:
    with pytest.raises(DataError, match=r"logits \[B, moments, V\]|one output"):
        _train("ctc", "sound_tokenizer", recordings, tmp_path / "a", target_field="transcript")
    row = {"audio": "audio/0.wav", "transcript": "o" * (MOMENTS // 2 + 1)}
    long = tmp_path / "long"
    (long / "audio").mkdir(parents=True)
    (long / "audio" / "0.wav").write_bytes((recordings / "audio" / "0.wav").read_bytes())
    (long / "manifest.jsonl").write_text(json.dumps(row))
    with pytest.raises(DataError, match="moments"):  # each pair of equal letters needs a blank between them
        _train("ctc", "speech_ctc", long, tmp_path / "b", target_field="transcript")


def test_written_tunes_keep_their_rules() -> None:
    name, data = data_scores.scores_jsonl()
    assert (name, data) == data_scores.scores_jsonl()
    tunes = [json.loads(line)["text"] for line in data.decode().splitlines()]
    assert len(tunes) == data_scores.SCORES and len(set(tunes)) > 0.9 * len(tunes)
    for tune in tunes[:200]:
        head, *bars = [part.strip() for part in tune.strip("| ").split("|")]
        _, key, _, metre = head.split()
        notes = [[(n[:-1], int(n[-1])) for n in bar.split()] for bar in bars]
        assert all(sum(length for _, length in bar) == int(metre) for bar in notes)
        assert {pitch for bar in notes for pitch, _ in bar} <= set(data_scores.KEYS[key])
        assert notes[0] == notes[2] and notes[3] == [(key, int(metre))]


def test_a_score_writer_trains_without_a_tokenizer(tmp_path: Path) -> None:
    lines = data_scores.scores_jsonl()[1].decode().splitlines()[:60]
    (tmp_path / "tunes.jsonl").write_text("\n".join(lines))
    result = _train("language_modeling", "score_writer", tmp_path / "tunes.jsonl", tmp_path / "model")
    assert result["metrics"]["val_perplexity"] < VOCAB
    assert graph_runtime.load(tmp_path / "model").generate("key C metre 3 |", max_new_tokens=4)["completion"]
