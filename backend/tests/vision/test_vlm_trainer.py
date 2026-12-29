"""Fine-tuning a vision-language model on image-caption pairs: LoRA on the language side, caption-only loss, stop and
resume (D24 phase 3). A tiny LLaVA model built from config, no downloads, CPU, a few seconds."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from first_party_plugins import registered, use
from ml.vlm_fixtures import build_pairs, build_tiny_vlm

from backend.core.engines.ml.backends import backend_for
from backend.core.engines.ml.modalities.image_text.data import read_pairs
from backend.core.engines.ml.modalities.image_text.vlm import PairBatcher, VLMTrainingParams
from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.tasks import check_task

use("modelwright-vision")
from modelwright_vision.trainer import train_vlm


@pytest.fixture(scope="module", autouse=True)
def plugin() -> Iterator[None]:
    with registered("modelwright-vision"):
        yield


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_vlm(tmp_path_factory.mktemp("tiny-vlm"))


def _params(tiny: Path, tmp_path: Path, **overrides: Any) -> VLMTrainingParams:
    base: dict[str, Any] = {
        "dataset_path": str(build_pairs(tmp_path / "data")),
        "output_dir": str(tmp_path / "out"),
        "model_name": str(tiny),
        "max_steps": 6,
        "num_epochs": 3,
        "batch_size": 2,
        "learning_rate": 5e-3,
        "device": "cpu",
        "validation_split": 0,
        "max_new_tokens": 6,
        "warmup_ratio": 0.0,
    }
    return VLMTrainingParams(**{**base, **overrides})


def test_the_registries_know_the_vlm_backend_and_task() -> None:
    assert backend_for("image_text", "image_captioning").name == "hf-vlm"
    check_task("image_text", "image_captioning")
    with pytest.raises(ValueError, match="not available for text data"):
        check_task("text", "image_captioning")


def test_only_the_caption_carries_loss(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(tiny))
    model = AutoModelForImageTextToText.from_pretrained(str(tiny))
    pairs = read_pairs(build_pairs(tmp_path / "d"), "train")[:2]
    batch = PairBatcher(processor, model, "describe this image briefly.", 32).batch(pairs)
    labels, ids = batch["labels"], batch["input_ids"]
    for row, pair in enumerate(pairs):
        kept = ids[row][labels[row] != -100]
        text = processor.tokenizer.decode(kept)
        assert text.replace(" ", "") == f"{pair.caption}</s>".replace(" ", "")  # the caption and the end token only
    assert (labels[ids == model.config.image_token_id] == -100).all()


def test_training_adapts_only_lora_and_projector_and_saves_a_loadable_model(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    before = AutoModelForImageTextToText.from_pretrained(str(tiny)).state_dict()
    reports: list[tuple[float | None, str]] = []
    params = _params(tiny, tmp_path, validation_split=0.0)
    result = train_vlm(params, RunHooks(report=lambda p, m, x: reports.append((p, m))))
    assert result["metrics"]["steps"] == 6 and result["metrics"]["eval_loss"] > 0  # the dataset's own validation split
    assert result["parameters"]["trainable"] < result["parameters"]["total"] / 2
    assert result["pairs"] == {"train": 10, "validation": 2} and not result["stopped_early"]
    losses = [h["loss"] for h in result["history"]]
    assert losses[-1] < losses[0]
    assert any("Step 6/6" in m for _, m in reports)

    out = Path(result["model_path"])
    assert (out / "lora_adapter").is_dir() and (out / "training_summary.json").is_file()
    assert not (out / "checkpoints").exists()  # a completed run clears them
    after = AutoModelForImageTextToText.from_pretrained(str(out)).state_dict()
    changed = {k for k in before if k in after and not torch.equal(before[k], after[k])}
    assert changed, "nothing was trained"
    assert not any("vision_tower" in k for k in changed)  # the vision encoder is frozen
    assert any("language_model" in k and "q_proj" in k for k in changed)  # LoRA, merged
    assert any("multi_modal_projector" in k for k in changed)  # the projector trains
    assert not any(k.endswith("embed_tokens.weight") for k in changed)  # embeddings stay as they were
    assert AutoProcessor.from_pretrained(str(out)).tokenizer is not None
    assert len(result["samples"]) == 2 and all("prediction" in s for s in result["samples"])


def test_the_projector_can_stay_frozen(tiny: Path, tmp_path: Path) -> None:
    from transformers import AutoModelForImageTextToText

    before = AutoModelForImageTextToText.from_pretrained(str(tiny)).state_dict()
    result = train_vlm(_params(tiny, tmp_path, train_projector=False, max_steps=3))
    after = AutoModelForImageTextToText.from_pretrained(result["model_path"]).state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if "multi_modal_projector" in k)


def test_stop_saves_a_checkpoint_and_resume_continues_it(tiny: Path, tmp_path: Path) -> None:
    seen = {"steps": 0}

    def control() -> str | None:
        return "stopped" if seen["steps"] >= 3 else None

    def report(progress: float | None, message: str, metrics: dict[str, Any]) -> None:
        seen["steps"] = metrics.get("step", seen["steps"])

    saved: list[bool] = []
    first = train_vlm(
        _params(tiny, tmp_path, max_steps=8),
        RunHooks(report=report, control=control, checkpoint_saved=lambda: saved.append(True)),
    )
    assert first["stopped_early"] and first["metrics"]["steps"] == 3 and saved
    assert first["checkpoint"] and Path(first["checkpoint"]).name == "checkpoint-3"
    assert (tmp_path / "out" / "checkpoints" / "checkpoint-3" / "adapter" / "adapter_model.safetensors").is_file()

    resumed = train_vlm(
        _params(tiny, tmp_path, max_steps=8, output_dir=str(tmp_path / "out2"), resume_from=str(tmp_path / "out"))
    )
    assert resumed["resumed_from"].endswith("checkpoint-3") and resumed["metrics"]["steps"] == 8
    assert [h["step"] for h in resumed["history"]] == list(range(1, 9))  # the earlier steps are kept in the history
    assert not resumed["stopped_early"]


def test_a_run_that_resumes_matches_an_uninterrupted_one(tiny: Path, tmp_path: Path) -> None:
    straight = train_vlm(_params(tiny, tmp_path / "a", max_steps=6, lora_dropout=0.0))
    seen = {"steps": 0}
    train_vlm(
        _params(tiny, tmp_path / "b", max_steps=6, lora_dropout=0.0),
        RunHooks(
            report=lambda p, m, x: seen.update(steps=x.get("step", seen["steps"])),
            control=lambda: "stopped" if seen["steps"] >= 2 else None,
        ),
    )
    resumed = train_vlm(
        _params(
            tiny,
            tmp_path / "b",
            max_steps=6,
            lora_dropout=0.0,
            output_dir=str(tmp_path / "b2"),
            resume_from=str(tmp_path / "b" / "out"),
        )
    )
    # same data order, optimizer and schedule (dropout off: its random draws are not replayed): the last losses agree
    assert resumed["history"][-1]["loss"] == pytest.approx(straight["history"][-1]["loss"], rel=1e-3, abs=1e-3)


def test_a_target_stops_training_and_bad_settings_are_refused(tiny: Path, tmp_path: Path) -> None:
    hit = train_vlm(
        _params(tiny, tmp_path / "t", max_steps=20, target_metric="eval_loss", target_op="<=", target_value=1e9)
    )
    assert hit["target_met"] and hit["metrics"]["steps"] < 20
    with pytest.raises(ValueError, match="No checkpoint to resume from"):
        train_vlm(_params(tiny, tmp_path / "r", resume_from=str(tmp_path / "nothing")))
    with pytest.raises(ValueError, match="Unknown scheduler"):
        train_vlm(_params(tiny, tmp_path / "s", scheduler="nope"))
    with pytest.raises(ValueError, match="Set the pretrained"):
        train_vlm(_params(tiny, tmp_path / "m", model_name=""))


# ---------------------------------------------------------------- the training stage


def _job(tiny: Path, tmp_path: Path, **settings: Any) -> Any:
    from backend.core.pipeline.engine.job_builder import build_job

    job = build_job(
        "training",
        {
            "modality": "image_text",
            "model_type": "vlm",
            "model_name": str(tiny),
            "dataset_path": str(build_pairs(tmp_path / "data")),
            "max_steps": 4,
            "batch_size": 2,
            "num_epochs": 3,
            "learning_rate": 5e-3,
            "device": "cpu",
            "output_model_path": str(tmp_path / "out"),
            **settings,
        },
    )
    job.metadata["project_id"] = "default"
    return job


@pytest.mark.asyncio
async def test_the_training_stage_fine_tunes_a_vlm_and_reports_the_result(tiny: Path, tmp_path: Path) -> None:
    from backend.core.features.stages.training import TrainingHandler

    job = _job(tiny, tmp_path)
    result = await TrainingHandler().execute(job)
    assert result["success"] and result["task"] == "image_captioning" and result["metrics"]["steps"] == 4
    assert job.config.learning_task == "image_captioning" and job.config.output_model_path == str(tmp_path / "out")
    assert "vision-language model" in result["summary"] and "validation perplexity" in result["summary"]
    assert (tmp_path / "out" / "config.json").is_file() and job.metadata["metric_series"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"model_name": ""}, "Set the pretrained vision-language model"),
        ({"modality": "text"}, "train on the Image and caption data type"),
        ({"model_type": "gpt"}, "train on the Image and caption data type"),
    ],
)
async def test_the_stage_refuses_a_vlm_setup_that_does_not_fit(
    tiny: Path, tmp_path: Path, settings: dict[str, Any], message: str
) -> None:
    from backend.core.features.stages.training import TrainingHandler

    job = _job(tiny, tmp_path, **settings)
    with pytest.raises(ValueError, match=message):
        await TrainingHandler().execute(job)


def test_the_catalog_offers_the_vlm_family_with_its_own_fields() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    family = next(f for f in training["fields"] if f["key"] == "model_type")
    assert not next(o for o in family["options"] if o["value"] == "vlm").get("disabled")
    shown = {f["key"] for f in training["fields"] if f.get("showWhen") == {"model_type": ["vlm"]}}
    assert {"model_name", "vlm_prompt", "lora_r", "train_projector"} <= shown
    assert next(f for f in training["fields"] if f["key"] == "vlm_prompt")["default"] == "Describe this image briefly."


# ---------------------------------------------------------------- evaluation (D24 phase 4)


@pytest.fixture(scope="module")
def trained(tiny: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("trained")
    result = train_vlm(_params(tiny, base, max_steps=30, num_epochs=30, learning_rate=1e-2))
    return Path(result["model_path"])


def test_a_saved_model_is_recognised_and_remembers_its_prompt(trained: Path, tiny: Path) -> None:
    from backend.core.engines.ml.runtime import vlm_runtime

    assert vlm_runtime.is_vlm_model(trained) and vlm_runtime.is_vlm_model(tiny)
    assert vlm_runtime.trained_prompt(trained) == "Describe this image briefly."
    assert not vlm_runtime.is_vlm_model(trained / "checkpoints")


def test_evaluation_scores_captions_and_lists_the_wrong_ones_first(trained: Path, tmp_path: Path) -> None:
    from backend.core.engines.ml.evaluation.vlm_model import evaluate_vlm

    seen: list[float] = []
    result = evaluate_vlm(
        str(trained),
        str(build_pairs(tmp_path / "data")),
        batch_size=3,
        max_new_tokens=6,
        report=lambda p, m: seen.append(p),
    )
    m = result["metrics"]
    assert result["split"] == "validation" and m["images"] == 2 and m["pairs"] == 2  # green0 and black0
    assert 0 <= m["bleu4"] <= 1 and 0 <= m["cider"] <= 10 and 0 <= m["exact_match"] <= 1
    assert m["loss"] > 0 and m["perplexity"] >= 1 and seen == sorted(seen)
    sample = result["samples"][0]
    assert set(sample) == {"image", "references", "prediction", "exact"} and sample["references"]
    flags = [s["exact"] for s in result["samples"]]
    assert flags == sorted(flags)  # False before True


def test_evaluation_uses_the_test_split_when_there_is_one_and_says_when_it_samples_train(
    trained: Path, tmp_path: Path
) -> None:
    import json

    from backend.core.engines.ml.evaluation.vlm_model import evaluate_vlm

    data = build_pairs(tmp_path / "data")
    rows = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()]
    for row in rows:
        row["split"] = "test" if row["image"].startswith("images/red") else "train"
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tested = evaluate_vlm(str(trained), str(data), max_new_tokens=4)
    assert tested["split"] == "test" and tested["metrics"]["images"] == 3 and tested["note"] is None
    for row in rows:
        row["split"] = "train"
    (data / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sampled = evaluate_vlm(str(trained), str(data), max_images=2, max_new_tokens=4)
    assert (
        sampled["split"] == "train"
        and sampled["metrics"]["images"] == 2
        and "sample of the training split" in sampled["note"]
    )


@pytest.mark.asyncio
async def test_the_evaluation_stage_reports_caption_metrics_and_checks_criteria(trained: Path, tmp_path: Path) -> None:
    from backend.core.features.stages.evaluation import EvaluationHandler
    from backend.core.pipeline.engine.job_builder import build_job

    job = build_job(
        "evaluation",
        {
            "model_path": str(trained),
            "dataset_path": str(build_pairs(tmp_path / "data")),
            "batch_size": 2,
            "max_batches": 2,
            "criteria": "bleu4 >= 0, perplexity >= 1",
            "fail_on_criteria": True,
        },
    )
    job.metadata["project_id"] = "default"
    result = await EvaluationHandler().execute(job)
    assert "BLEU-4" in result["summary"] and "CIDEr" in result["summary"] and result["criteria_passed"]
    assert Path(result["report_path"]).is_file() and job.config.evaluation_results["images"] == 2


# ---------------------------------------------------------------- serving (D24 phase 4)


def _png_b64(colour: tuple[int, int, int] = (200, 0, 0), size: tuple[int, int] = (40, 30)) -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _vlm_server(trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Any:
    import importlib
    import sys

    from fastapi.testclient import TestClient

    from backend.core.engines.ml.serving import deploy

    monkeypatch.setattr(
        deploy, "_versions", lambda: {"torch": "2.14.0", "transformers": "5.0.0", "torchvision": "0.29.2"}
    )
    ctx = deploy.build_context(str(trained), tmp_path / "ctx")
    monkeypatch.setenv("MODEL_DIR", str(ctx / "model"))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.syspath_prepend(str(ctx))
    for name in ("server", "vlm_runtime", "server_metrics"):
        sys.modules.pop(name, None)
    module = importlib.import_module("server")
    monkeypatch.setitem(sys.modules, "server", module)
    return ctx, TestClient(module.app)


def test_the_build_context_for_a_vlm_ships_the_runtime_and_a_matching_dockerfile(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _ = _vlm_server(trained, tmp_path, monkeypatch)
    assert (ctx / "vlm_runtime.py").is_file() and not (ctx / "graph_runtime.py").exists()
    assert "/caption" in (ctx / "server.py").read_text()
    docker = (ctx / "Dockerfile").read_text()
    assert "torch==2.14.0 torchvision==0.29.2" in docker and "COPY server.py server_metrics.py vlm_runtime.py" in docker
    assert not (ctx / "model" / "checkpoints").exists() and not (ctx / "model" / "lora_adapter").exists()


def test_the_build_context_refuses_a_vlm_without_torchvision(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.ml.serving import deploy

    monkeypatch.setattr(deploy, "_versions", lambda: {"torch": "2.14.0", "transformers": "5.0.0", "torchvision": ""})
    with pytest.raises(deploy.DeploymentError, match="needs torchvision"):
        deploy.build_context(str(trained), tmp_path / "ctx")


def test_the_server_captions_an_image_on_both_routes(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, client = _vlm_server(trained, tmp_path, monkeypatch)
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/info").json()
    assert info["task"] == "image_captioning" and info["endpoints"] == ["/predict", "/caption"]
    assert info["prompt"] == "Describe this image briefly." and info["metrics"]["steps"] == 30

    first = client.post("/caption", json={"image": _png_b64(), "max_new_tokens": 5})
    assert first.status_code == 200, first.text
    body = first.json()
    assert isinstance(body["caption"], str) and body["prompt"] == "Describe this image briefly."
    again = client.post("/caption", json={"image": f"data:image/png;base64,{_png_b64()}", "max_new_tokens": 5}).json()
    assert again["caption"] == body["caption"]  # greedy: the same image gives the same caption

    shared = client.post(
        "/predict", json={"inputs": [_png_b64(), _png_b64((0, 0, 200))], "parameters": {"max_new_tokens": 5}}
    )
    assert shared.status_code == 200, shared.text
    predictions = shared.json()["predictions"]
    assert len(predictions) == 2 and predictions[0]["caption"] == body["caption"]


@pytest.mark.parametrize(
    ("route", "payload", "message"),
    [
        ("/caption", {"image": "not base64!!"}, "not valid base64"),
        ("/caption", {"image": "aGVsbG8="}, "not a readable image"),
        ("/predict", {"inputs": []}, "Send 1 to"),
        ("/predict", {"inputs": ["x"] * 9}, "Send 1 to"),
        ("/predict", {"inputs": "x", "parameters": {"max_new_tokens": 0}}, "whole number from 1 to 512"),
        ("/predict", {"inputs": "x", "parameters": {"prompt": 5}}, "must be text"),
    ],
)
def test_the_server_refuses_bad_requests_with_a_reason(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, payload: dict[str, Any], message: str
) -> None:
    _, client = _vlm_server(trained, tmp_path, monkeypatch)
    response = client.post(route, json=payload)
    assert response.status_code in (400, 422) and message in response.text


def test_the_server_refuses_oversized_pictures_and_honours_the_api_key(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.engines.ml.runtime import vlm_runtime

    _, client = _vlm_server(trained, tmp_path, monkeypatch, API_KEY="secret")
    assert client.get("/health").status_code == 200
    assert client.post("/caption", json={"image": _png_b64()}).status_code == 401
    monkeypatch.setattr(vlm_runtime, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(vlm_runtime.ImageInputError, match="pixels"):
        vlm_runtime.decode_image(_png_b64(size=(40, 30)))
    monkeypatch.setattr(vlm_runtime, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(vlm_runtime.ImageInputError, match="over"):
        vlm_runtime.decode_image(_png_b64())


# ---------------------------------------------------------------- batch inference and model facts (D24 phase 4)


def test_batch_inference_captions_each_distinct_image_of_a_dataset_or_folder(trained: Path, tmp_path: Path) -> None:
    import json

    from backend.core.engines.ml.inference.batch import BatchInferenceError, run_batch_inference
    from backend.core.engines.ml.inference.config import BatchInferenceConfig

    cfg = BatchInferenceConfig(batch_size=5, max_new_tokens=5, prompt="What colour is it?").model_dump()
    data = build_pairs(tmp_path / "data")  # 12 images, one caption each
    summary = run_batch_inference(str(trained), str(data), tmp_path / "out", cfg)
    assert summary["model_kind"] == "vlm" and summary["rows"] == 12 and summary["rows_available"] == 12
    rows = [json.loads(line) for line in (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()]
    assert [r["file"] for r in rows][:2] == ["images/red0.png", "images/red1.png"]
    assert all(isinstance(r["caption"], str) for r in rows)

    folder_run = run_batch_inference(str(trained), str(data / "images"), tmp_path / "out2", {**cfg, "max_rows": 4})
    assert folder_run["rows"] == 4
    first = json.loads((tmp_path / "out2" / "predictions.jsonl").read_text().splitlines()[0])
    assert first["file"] == "black0.png"  # relative to the folder it was pointed at

    with pytest.raises(BatchInferenceError, match="folder of images or an image-text dataset"):
        run_batch_inference(str(trained), str(data / "manifest.jsonl"), tmp_path / "out3", cfg)


def test_batch_inference_stops_and_keeps_the_captions_written(trained: Path, tmp_path: Path) -> None:
    from backend.core.engines.ml.inference.batch import run_batch_inference
    from backend.core.engines.ml.inference.config import BatchInferenceConfig

    seen = {"rows": 0}
    summary = run_batch_inference(
        str(trained),
        str(build_pairs(tmp_path / "data")),
        tmp_path / "out",
        BatchInferenceConfig(batch_size=4, max_new_tokens=3).model_dump(),
        RunHooks(
            report=lambda p, m, x: seen.update(rows=x.get("rows", seen["rows"])),
            control=lambda: "stopped" if seen["rows"] >= 4 else None,
        ),
    )
    assert summary["stopped"] and summary["rows"] == 4
    assert len((tmp_path / "out" / "predictions.jsonl").read_text().splitlines()) == 4


def test_the_registry_describes_a_vlm_and_the_usage_shows_its_route(trained: Path, tmp_path: Path) -> None:
    from backend.core.engines.ml.serving.deploy import usage
    from backend.core.features.inference.jobs import _prediction
    from backend.core.features.registry.model_files import describe_model

    facts = describe_model(str(trained))
    assert (facts["kind"], facts["input_kind"], facts["task"]) == ("vlm", "image_text", "image_captioning")
    assert facts["parameters"] and "base64" in facts["input_spec"]
    snippets = usage("http://localhost:9000", str(trained), with_key=True)
    assert "/caption" in snippets["caption"] and "X-API-Key" in snippets["caption"] and "generate" not in snippets
    assert _prediction({"file": "a.png", "caption": "a red square"})["completion"] == "a red square"
