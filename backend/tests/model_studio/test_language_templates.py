"""The language-model and ViT templates (B7) train: a few steps on a tiny local dataset lower the loss."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.core.engines.ml.training.programs import ProgramParams, run_program
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template, listed
from backend.core.engines.model_studio.trainer import GraphTrainingParams, train_graph
from backend.core.engines.model_studio.validator import analyze

from .test_language_programs import _corpus


def _package(template_id: str) -> dict[str, Any]:
    template = get_template(template_id)
    assert template is not None
    return copy.deepcopy(template["package"])


@pytest.mark.parametrize(
    ("template_id", "program"),
    [
        ("tiny_gpt", "language_modeling"),
        ("tiny_llama", "language_modeling"),
        ("mamba_lm", "language_modeling"),
        ("moe_decoder", "language_modeling"),
        ("bert_mlm", "masked_language_modeling"),
    ],
)
def test_language_templates_train(tmp_path: Path, template_id: str, program: str) -> None:
    package = _package(template_id)
    a = analyze(ModelPackage.model_validate(package))
    assert not a.errors, [d.message for d in a.errors]
    assert "head" in a.ties  # the output head shares the embedding
    result = run_program(
        ProgramParams(
            program=program,
            package=package,
            dataset_path=str(_corpus(tmp_path, lines=20)),
            output_dir=str(tmp_path / "out"),
            learning_rate=2e-3,
            batch_size=8,
            num_epochs=3,
            device="cpu",
            validation_split=0.1,
            options={"block_size": 32},
        )
    )
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"], history


def test_vit_tiny_trains_on_an_image_folder(tmp_path: Path) -> None:
    rng = np.random.RandomState(0)
    for label, channel in (("red", 0), ("blue", 2)):
        (tmp_path / "images" / label).mkdir(parents=True)
        for i in range(12):
            pixels = rng.randint(0, 60, (32, 32, 3)).astype(np.uint8)
            pixels[..., channel] = 200
            Image.fromarray(pixels).save(tmp_path / "images" / label / f"{i}.png")
    package = _package("vit_tiny")
    nodes = package["definitions"]["Model"]["nodes"]
    next(n for n in nodes if n["id"] == "head")["params"]["out_features"] = 2
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(tmp_path / "images"),
            output_dir=str(tmp_path / "out"),
            num_epochs=3,
            batch_size=8,
            learning_rate=5e-4,
            early_stopping_patience=0,
            validation_split=0.2,
            device="cpu",
        )
    )
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"], history


def test_vit_tiny_has_vit_tiny_sizes() -> None:
    a = analyze(ModelPackage.model_validate(_package("vit_tiny")))
    assert not a.errors
    layers = [n for n in a.order if a.components[n.id].id == "core.attn.TransformerEncoderLayer"]
    assert len(layers) == 12 and {a.params[n.id]["d_model"] for n in layers} == {192}
    assert 5_000_000 < sum(a.param_counts.values()) < 6_000_000  # ViT-Tiny has about 5.7M parameters


def test_the_encoder_decoder_template_trains_and_serves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.engines.ml.serving.deploy import build_context

    from .test_graph_model_stages import _server
    from .test_seq2seq_program import pairs_file

    result = run_program(
        ProgramParams(
            program="seq2seq",
            package=_package("transformer_seq2seq"),
            dataset_path=str(pairs_file(tmp_path / "pairs.jsonl", repeats=4)),
            output_dir=str(tmp_path / "model"),
            learning_rate=1e-3,
            batch_size=8,
            num_epochs=3,
            device="cpu",
            validation_split=0.25,
        )
    )
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"], history
    assert {"val_bleu", "val_exact_match", "val_perplexity"} <= result["metrics"].keys()
    client = _server(build_context(str(tmp_path / "model"), tmp_path / "ctx"), monkeypatch)
    response = client.post("/generate", json={"prompt": "the cat", "max_new_tokens": 8})
    assert response.status_code == 200, response.text
    assert isinstance(response.json()["completion"], str) and response.json()["tokens"] <= 8


def test_the_image_question_template_trains_and_serves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import io

    from backend.core.engines.ml.serving.deploy import build_context

    from .test_graph_model_stages import _server
    from .test_records_program import _dataset, _image

    package = _package("image_question_classifier")
    next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == "head")["params"]["out_features"] = 2
    result = run_program(
        ProgramParams(
            program="records",
            package=package,
            dataset_path=str(_dataset(tmp_path / "data")),
            output_dir=str(tmp_path / "model"),
            learning_rate=3e-3,
            batch_size=8,
            num_epochs=4,
            device="cpu",
            validation_split=0.25,
            options={"input_map": "image:photo"},
        )
    )
    history = result["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"], history
    client = _server(build_context(str(tmp_path / "model"), tmp_path / "ctx"), monkeypatch)
    buffer = io.BytesIO()
    _image("red", np.random.RandomState(3)).save(buffer, format="PNG")
    record = {"photo": base64.b64encode(buffer.getvalue()).decode(), "question": "what colour is it"}
    response = client.post("/predict", json={"records": [record]})
    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["label"] in ("red", "blue")


def test_templates_do_not_draw_two_things_in_one_place() -> None:
    """ISS-0623: with both inputs at one point, the diffusion Transformer seemed to have a single input."""
    for template in listed():
        package = _package(template.id)
        for name, layout in package.get("layout", {}).items():
            places = [tuple(place) for place in layout.values()]
            assert len(set(places)) == len(places), (template.id, name)
