"""Stage building blocks: preprocessing, tokenizer, training, optimization, serving context, wiring."""

import itertools
import json
import os
import sys

import pytest

from backend.common.enums import NodeType
from backend.common.job_models import FinetuningJob, PreprocessingJob, TrainingJob
from backend.core.engines.ml.modalities.text.corpus import load_texts
from backend.core.engines.ml.modalities.text.preprocess import PreprocessOptions, chunk_words, clean_text, preprocess
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine.artifact_resolver import ArtifactResolutionError, resolve_job_inputs

TOPIC_SENTENCES = [
    "Volcanoes form where magma from the mantle reaches the surface of the Earth.",
    "Basaltic eruptions produce fluid lava flows that can travel many kilometres.",
    "Explosive eruptions eject ash and pumice high into the atmosphere.",
    "Stratovolcanoes are built from alternating layers of lava and tephra.",
    "Shield volcanoes have gentle slopes formed by low-viscosity lava.",
    "Volcanic gases include water vapour, carbon dioxide and sulfur dioxide.",
]


@pytest.fixture
def raw_corpus(tmp_path):
    docs = []
    for i in range(12):
        body = " ".join(TOPIC_SENTENCES[(i + k) % len(TOPIC_SENTENCES)] for k in range(8))
        docs.append(
            {
                "id": f"d{i}",
                "content": f"Document {i}. {body} See https://example.org/{i} [12]",
                "metadata": {"title": f"Doc {i}", "scraper": "wikipedia"},
                "source": "wikipedia",
            }
        )
    docs.append(dict(docs[0], id="dup"))  # exact duplicate
    docs.append({"id": "short", "content": "Too short."})  # filtered
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(docs))
    return path


def test_clean_text_keeps_case_and_punctuation_but_drops_urls_and_citations():
    out = clean_text("Mount  Etna erupted[3] in 2021!  See https://x.org now.", PreprocessOptions())
    assert out == "Mount Etna erupted in 2021! See now."


def test_chunk_words_overlaps_and_covers_text():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_words(text, 40, 10)
    assert [len(c.split()) for c in chunks][:2] == [40, 40]
    assert chunks[1].split()[0] == "w30"
    assert chunks[-1].split()[-1] == "w99"


def test_preprocess_dedupes_filters_and_splits(raw_corpus, tmp_path):
    out = preprocess(
        str(raw_corpus),
        tmp_path / "processed",
        PreprocessOptions(chunk_size_words=30, validation_split=0.2, dedup_threshold=0.95),
    )
    s = out["stats"]
    assert s["input_documents"] == 14
    assert s["too_short"] == 1 and s["exact_duplicates"] == 1
    assert s["train_chunks"] > 0 and s["validation_chunks"] > 0
    train = load_texts(out["output_path"], split="train")
    assert all("https://" not in t and "[12]" not in t for t in train)


def test_tokenizer_trains_and_loads_with_autotokenizer(raw_corpus, tmp_path):
    from transformers import AutoTokenizer

    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer

    data = preprocess(str(raw_corpus), tmp_path / "p", PreprocessOptions())["output_path"]
    for kind in ("bpe", "wordpiece", "unigram"):
        out = train_tokenizer(data, tmp_path / f"tok_{kind}", kind, vocab_size=300, min_frequency=1)
        tok = AutoTokenizer.from_pretrained(out["output_path"])
        ids = tok("Volcanoes erupt")["input_ids"]
        assert ids and out["stats"]["vocab_size"] > 50


def test_scratch_training_quantization_and_serving_context(raw_corpus, tmp_path):
    from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
    from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, train_language_model
    from backend.core.engines.ml.optimization.optimize import optimize_model
    from backend.core.engines.ml.runtime.hooks import RunHooks
    from backend.core.engines.ml.serving.deploy import build_context

    data = preprocess(str(raw_corpus), tmp_path / "p", PreprocessOptions(chunk_size_words=40))["output_path"]
    tok = train_tokenizer(data, tmp_path / "tok", "bpe", vocab_size=400, min_frequency=1)["output_path"]
    messages = []
    stopped_after = {"n": 0}

    def control():
        stopped_after["n"] += 1
        return "stopped" if stopped_after["n"] > 6 else None

    result = train_language_model(
        LMTrainingParams(
            dataset_path=data,
            output_dir=str(tmp_path / "model"),
            init="scratch",
            tokenizer_path=tok,
            n_layer=1,
            n_embd=32,
            n_head=2,
            max_steps=50,
            batch_size=2,
            max_length=32,
            learning_rate=1e-3,
            num_epochs=50,
        ),
        RunHooks(report=lambda p, m, x: messages.append(m), control=control),
    )
    assert json.loads(json.dumps(result))["params"]["extras"]["ema_decay"] == 0  # open pages get it as JSON (ISS-0650)
    assert result["stopped_early"] is True and result["metrics"]["steps"] < 50
    assert (tmp_path / "model" / "config.json").exists()
    assert any("Step" in m for m in messages)

    ev = evaluate_language_model(result["model_path"], data, max_length=32, max_batches=2)
    assert ev["metrics"]["perplexity"] > 1

    opt = optimize_model(result["model_path"], tmp_path / "q", "quantization")
    assert opt["format"] == "quantized_state_dict"
    assert evaluate_language_model(opt["model_path"], data, max_length=32, max_batches=1)["metrics"]["loss"] > 0

    ctx = build_context(opt["model_path"], tmp_path / "ctx")
    dockerfile = (ctx / "Dockerfile").read_text()
    assert "download.pytorch.org/whl/cpu" in dockerfile and "COPY model /app/model" in dockerfile
    assert (ctx / "model" / "weights.quantized.pt").exists() and (ctx / "server.py").exists()
    assert "USER model" in dockerfile
    # The server runs as a non-root user, so the copied model must be readable by everyone (not writable).
    assert all(p.stat().st_mode & 0o777 in (0o644, 0o755) for p in (ctx / "model").rglob("*"))

    # The generated server loads the int8 state dict and enforces the optional API key (ISS-0003, ISS-0024).
    import types

    from fastapi.testclient import TestClient

    from backend.core.engines.ml.serving.deploy import SERVER_PY

    sys.path.insert(0, str(ctx))  # the server imports server_metrics.py from its build context
    for key in ("", "s3cret"):
        os.environ["MODEL_DIR"], os.environ["API_KEY"] = str(ctx / "model"), key
        sys.modules.pop("server_metrics", None)  # fresh counters for each server
        try:
            server = types.ModuleType("model_server")
            exec(compile(SERVER_PY, "server.py", "exec"), server.__dict__)
        finally:
            del os.environ["MODEL_DIR"], os.environ["API_KEY"]
        client = TestClient(server.app)
        assert client.get("/health").status_code == 200
        headers = {"X-API-Key": key} if key else {}
        if key:
            assert client.get("/info").status_code == 401
            assert client.get("/info", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/info", headers=headers).json()["optimization"]["format"] == "quantized_state_dict"
        out = client.post("/generate", json={"prompt": "Volcanoes", "max_new_tokens": 3}, headers=headers)
        assert out.status_code == 200 and out.json()["tokens"] >= 1
        pred = client.post(
            "/predict", json={"inputs": ["Volcanoes", "Lava"], "parameters": {"max_new_tokens": 2}}, headers=headers
        )
        assert pred.status_code == 200 and len(pred.json()["predictions"]) == 2
        assert pred.json()["predictions"][0]["tokens"] >= 1
        assert client.post("/predict", json={"inputs": []}, headers=headers).status_code == 400
        assert client.get("/metrics", headers=headers).json()["requests"] == 3  # counted by server_metrics
    sys.path.remove(str(ctx))
    sys.modules.pop("server_metrics", None)


def _chain(*specs):
    p = Pipeline(name="wiring")
    for node_id, node_type, job in specs:
        p.add_node(PipelineNode(id=node_id, name=node_id, type=node_type, job=job))
    for (a, *_), (b, *_) in itertools.pairwise(specs):
        p.add_edge(PipelineEdge(source=a, target=b))
    return p


def test_inputs_wire_from_nearest_upstream_outputs_and_refs():
    prep, train, ft = PreprocessingJob(), TrainingJob(), FinetuningJob()
    p = _chain(
        ("collect", NodeType.DATA_INGESTION, None),
        ("prep", NodeType.DATA_PROCESSING, prep),
        ("tok", NodeType.TOKENIZATION, None),
        ("train", NodeType.MODEL_TRAINING, train),
        ("ft", NodeType.MODEL_FINETUNING, ft),
    )
    p.nodes["collect"].metadata["output"] = {"output_path": "/raw.json"}
    assert resolve_job_inputs(prep, p, "prep") == {"config.input_path": "/raw.json"}

    p.nodes["prep"].metadata["output"] = {"output_path": "/processed"}
    p.nodes["tok"].metadata["output"] = {"output_path": "/tok"}
    assert resolve_job_inputs(train, p, "train") == {
        "dataset_config.dataset_path": "/processed",
        "config.tokenizer_path": "/tok",
    }

    p.nodes["train"].metadata["output"] = {"model_path": "/model"}
    ft.dataset_config.dataset_path = "@stage:collect:raw_data"  # explicit ref wins over nearest
    wired = resolve_job_inputs(ft, p, "ft")
    assert wired == {"base_model_config.model_path": "/model", "dataset_config.dataset_path": "/raw.json"}


def test_a_student_is_taught_by_the_model_of_an_earlier_training_step():
    def wired(distillation):
        teacher, student = TrainingJob(), TrainingJob()
        prep = PreprocessingJob()
        p = _chain(
            ("prep", NodeType.DATA_PROCESSING, prep),
            ("teacher", NodeType.MODEL_TRAINING, teacher),
            ("student", NodeType.MODEL_TRAINING, student),
        )
        p.nodes["prep"].metadata["output"] = {"output_path": "/rows"}
        p.nodes["teacher"].metadata["output"] = {"model_path": "/big"}
        student.config.distillation = distillation
        return resolve_job_inputs(student, p, "student")

    assert wired("logits")["config.teacher_model"] == "/big"
    assert "config.teacher_model" not in wired("off") and "config.teacher_model" not in wired("self")


def test_missing_required_input_has_a_clear_error():
    train = TrainingJob()
    p = _chain(("train", NodeType.MODEL_TRAINING, train))
    with pytest.raises(ArtifactResolutionError, match="connect a step that produces data"):
        resolve_job_inputs(train, p, "train")


def test_literal_paths_under_the_runtime_folder_are_kept():
    from backend.core.platform.config import settings

    inside = str(settings.RUNTIME_PATH / "data" / "uploads" / "data.jsonl")
    prep = PreprocessingJob()
    prep.config.input_path = inside
    p = _chain(("prep", NodeType.DATA_PROCESSING, prep))
    assert resolve_job_inputs(prep, p, "prep") == {}
    assert prep.config.input_path == inside


def test_literal_paths_outside_the_allowed_roots_are_refused(tmp_path, monkeypatch):
    from backend.core.platform.config import settings

    for value in ("/etc/passwd", str(settings.RUNTIME_PATH / ".." / "backend" / ".env")):
        prep = PreprocessingJob()
        prep.config.input_path = value
        with pytest.raises(ArtifactResolutionError, match="outside the folders"):
            resolve_job_inputs(prep, _chain(("prep", NodeType.DATA_PROCESSING, prep)), "prep")

    # A symlink inside an allowed root that points outside is refused too.
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [tmp_path / "allowed"])
    (tmp_path / "allowed").mkdir()
    (tmp_path / "secret.txt").write_text("x")
    (tmp_path / "allowed" / "link.txt").symlink_to(tmp_path / "secret.txt")
    prep = PreprocessingJob()
    prep.config.input_path = str(tmp_path / "allowed" / "link.txt")
    with pytest.raises(ArtifactResolutionError):
        resolve_job_inputs(prep, _chain(("prep", NodeType.DATA_PROCESSING, prep)), "prep")
    (tmp_path / "allowed" / "data.txt").write_text("y")
    prep.config.input_path = str(tmp_path / "allowed" / "data.txt")
    assert resolve_job_inputs(prep, _chain(("prep", NodeType.DATA_PROCESSING, prep)), "prep") == {}

    # Hub model names are not paths.
    ft = FinetuningJob()
    ft.base_model_config.model_path = "openai-community/gpt2"
    ft.dataset_config.dataset_path = inside_data = str(settings.RUNTIME_PATH / "data" / "x.jsonl")
    assert resolve_job_inputs(ft, _chain(("ft", NodeType.MODEL_FINETUNING, ft)), "ft") == {}
    assert ft.dataset_config.dataset_path == inside_data

    # The check can be turned off for a trusted single-user machine.
    monkeypatch.setattr(settings, "INPUT_PATH_CHECK", False)
    prep.config.input_path = "/etc/passwd"
    assert resolve_job_inputs(prep, _chain(("prep", NodeType.DATA_PROCESSING, prep)), "prep") == {}


def test_platform_files_in_the_runtime_folder_are_refused(tmp_path, monkeypatch):
    """ISS-0416: the secrets key, settings, logs, run database (with its sibling files), plugins and bundles lie under
    RUNTIME_PATH but are no step's input, nor is a folder that contains them; data and models still are."""
    from backend.core.platform.config import settings

    runtime = tmp_path / "var"
    monkeypatch.setattr(settings, "RUNTIME_PATH", runtime)
    monkeypatch.setattr(settings, "USER_CONFIG_PATH", runtime / "config")
    monkeypatch.setattr(settings, "LOG_PATH", runtime / "logs")
    monkeypatch.setattr(settings, "RUN_STORE_URL", "")
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [tmp_path])

    def resolve(value: str) -> None:
        prep = PreprocessingJob()
        prep.config.input_path = value
        resolve_job_inputs(prep, _chain(("prep", NodeType.DATA_PROCESSING, prep)), "prep")

    for private in ("keys/secrets.key", "config/settings.json", "config/backups/b.json", "logs/app.log", "runs.db",
                    "runs.db-wal", "runs.db.pre-merge-20261221", "plugins/p/plugin.py", "bundles/p.mwbundle", "", ".."):
        with pytest.raises(ArtifactResolutionError, match="platform files"):
            resolve(str(runtime / private))
    for allowed in ("data/uploads/ds_1/rows.csv", "models/run-1", "data/runs.jsonl"):
        resolve(str(runtime / allowed))

    # A path-only input (a training checkpoint) is checked the same way.
    train = TrainingJob()
    train.dataset_config.dataset_path = str(runtime / "data" / "x.jsonl")
    train.config.resume_from = str(runtime / "keys")
    with pytest.raises(ArtifactResolutionError, match="platform files"):
        resolve_job_inputs(train, _chain(("train", NodeType.MODEL_TRAINING, train)), "train")


def test_resume_from_outside_the_allowed_roots_is_refused():
    from backend.core.platform.config import settings

    job = TrainingJob()
    job.dataset_config.dataset_path = str(settings.RUNTIME_PATH / "data" / "x.jsonl")
    job.config.resume_from = "/srv/elsewhere/run"
    with pytest.raises(ArtifactResolutionError, match="resume_from"):
        resolve_job_inputs(job, _chain(("t", NodeType.MODEL_TRAINING, job)), "t")


@pytest.mark.parametrize("optimizer", ["sgd", "muon"])
def test_stopped_lm_run_keeps_a_checkpoint_and_resumes(raw_corpus, tmp_path, optimizer):
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
    from backend.core.engines.ml.modalities.text.trainer import (
        LMTrainingParams,
        latest_checkpoint,
        train_language_model,
    )
    from backend.core.engines.ml.runtime.hooks import RunHooks

    data = preprocess(str(raw_corpus), tmp_path / "p", PreprocessOptions(chunk_size_words=40))["output_path"]
    tok = train_tokenizer(data, tmp_path / "tok", "bpe", vocab_size=400, min_frequency=1)["output_path"]

    def params(out, **extra):
        return LMTrainingParams(
            dataset_path=data, output_dir=str(tmp_path / out), init="scratch", tokenizer_path=tok,
            n_layer=1, n_embd=32, n_head=2, max_steps=12, batch_size=2, max_length=32, learning_rate=1e-3,
            num_epochs=50, optimizer=optimizer, scheduler="cosine", mixed_precision="fp16", **extra,
        )

    calls = {"n": 0}

    def control():
        calls["n"] += 1
        return "stopped" if calls["n"] > 5 else None

    first = train_language_model(params("a"), RunHooks(control=control))
    assert first["stopped_early"] is True
    checkpoint = latest_checkpoint(tmp_path / "a")
    assert checkpoint is not None and first["checkpoint"] == str(checkpoint)
    import torch

    if not torch.cuda.is_available():
        assert first["precision_note"]  # fp16 on CPU falls back to fp32 and says so

    second = train_language_model(params("b", resume_from=str(tmp_path / "a")))
    assert second["resumed_from"] == str(checkpoint)
    assert second["stopped_early"] is False and second["metrics"]["steps"] == 12

    with pytest.raises(ValueError, match="No checkpoint"):
        train_language_model(params("c", resume_from=str(tmp_path / "p")))


def test_lm_trains_with_ema_param_groups_and_a_torch_optimizer(raw_corpus, tmp_path):
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
    from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, train_language_model
    from backend.core.engines.ml.training.options import OptimExtras

    data = preprocess(str(raw_corpus), tmp_path / "p", PreprocessOptions(chunk_size_words=40))["output_path"]
    tok = train_tokenizer(data, tmp_path / "tok", "bpe", vocab_size=400, min_frequency=1)["output_path"]
    result = train_language_model(LMTrainingParams(
        dataset_path=data, output_dir=str(tmp_path / "o"), init="scratch", tokenizer_path=tok, n_layer=1, n_embd=32,
        n_head=2, max_steps=4, num_epochs=5, batch_size=2, max_length=32, learning_rate=1e-3, optimizer="rmsprop",
        extras=OptimExtras(ema_decay=0.9, lr_multipliers="wte=0.1", deterministic=True)))
    assert result["optimizer"] == "rmsprop" and result["ema_decay"] == 0.9
    assert result["determinism"]["deterministic"] and result["metrics"]["steps"] == 4

    with pytest.raises(ValueError, match="no parameter"):
        train_language_model(LMTrainingParams(
            dataset_path=data, output_dir=str(tmp_path / "o2"), init="scratch", tokenizer_path=tok, n_layer=1,
            n_embd=32, n_head=2, max_steps=2, extras=OptimExtras(lr_multipliers="nothing_like_this=2")))


def test_output_paths_outside_the_runtime_folder_are_refused(tmp_path, monkeypatch):
    """ISS-0043: a step cannot be told to write outside RUNTIME_PATH."""
    from backend.core.platform.config import settings

    job = TrainingJob()
    job.dataset_config.dataset_path = str(settings.RUNTIME_PATH / "data" / "x.jsonl")
    job.config.output_model_path = str(tmp_path / "elsewhere")
    with pytest.raises(ArtifactResolutionError, match="output_model_path"):
        resolve_job_inputs(job, _chain(("t", NodeType.MODEL_TRAINING, job)), "t")

    job.config.output_model_path = str(settings.RUNTIME_PATH / "models" / "mine")
    resolve_job_inputs(job, _chain(("t", NodeType.MODEL_TRAINING, job)), "t")

    # A symlink inside the runtime folder that points outside is followed and refused.
    link = settings.RUNTIME_PATH / "temp" / f"iss43-{tmp_path.name}"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path)
    try:
        job.config.output_model_path = str(link / "out")
        with pytest.raises(ArtifactResolutionError):
            resolve_job_inputs(job, _chain(("t", NodeType.MODEL_TRAINING, job)), "t")
    finally:
        link.unlink()

    monkeypatch.setattr(settings, "INPUT_PATH_CHECK", False)
    job.config.output_model_path = str(tmp_path / "elsewhere")
    resolve_job_inputs(job, _chain(("t", NodeType.MODEL_TRAINING, job)), "t")


def test_a_step_cannot_read_another_projects_outputs_or_datasets(tmp_path, monkeypatch):
    """ISS-0416: whichever route made the step (a pipeline or a single job), a literal input in another project's
    output folder or uploaded dataset is refused when the step starts; its own project's, older flat outputs and
    anything outside the layout are not refused by this check."""
    from backend.core.platform.config import settings
    from backend.core.tenancy.projects import path_project, project_output_path

    runtime = tmp_path / "var"
    monkeypatch.setattr(settings, "RUNTIME_PATH", runtime)
    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", runtime / "data")
    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", runtime / "models")
    mine, theirs = "p_0000000000aa", "p_0000000000bb"
    uploads = runtime / "data" / "uploads"
    for dataset_id, project in (("0000000000d1", mine), ("0000000000d2", theirs)):
        (uploads / dataset_id).mkdir(parents=True)
        (uploads / dataset_id / "meta.json").write_text(json.dumps({"id": dataset_id, "project_id": project}))

    theirs_model = project_output_path(settings.MODEL_STORAGE_PATH, "training", theirs, "j9")
    assert path_project(theirs_model.resolve()) == theirs
    assert path_project((runtime / "models" / "training" / "j9").resolve()) is None  # older flat layout

    def run(value: str) -> None:
        prep = PreprocessingJob()
        prep.metadata["project_id"] = mine
        prep.config.input_path = value
        resolve_job_inputs(prep, _chain(("prep", NodeType.DATA_PROCESSING, prep)), "prep")

    for other in (theirs_model, uploads / "0000000000d2" / "rows.csv", runtime / "data" / "processed" / theirs / "j8"):
        with pytest.raises(ArtifactResolutionError, match="another project"):
            run(str(other))
    for fine in (
        project_output_path(settings.DATA_STORAGE_PATH, "processed", mine, "j7"),
        uploads / "0000000000d1" / "rows.csv",
        runtime / "models" / "training" / "j9",
    ):
        run(str(fine))

    # A training checkpoint is checked too, and temporary files (every project's previews) are platform files.
    train = TrainingJob()
    train.metadata["project_id"] = mine
    train.dataset_config.dataset_path = str(uploads / "0000000000d1" / "rows.csv")
    train.config.resume_from = str(theirs_model)
    with pytest.raises(ArtifactResolutionError, match="another project"):
        resolve_job_inputs(train, _chain(("train", NodeType.MODEL_TRAINING, train)), "train")
    monkeypatch.setattr(settings, "TEMP_PATH", runtime / "temp")
    with pytest.raises(ArtifactResolutionError, match="platform files"):
        run(str(runtime / "temp" / "previews" / "x.csv"))


def test_lm_evaluation_checks_the_evaluated_texts_against_the_training_texts(raw_corpus, tmp_path):
    from backend.core.engines.ml.modalities.text.evaluate import evaluate_language_model
    from backend.core.engines.ml.modalities.text.tokenizer import train_tokenizer
    from backend.core.engines.ml.modalities.text.trainer import LMTrainingParams, load_corpus, train_language_model

    data = preprocess(str(raw_corpus), tmp_path / "p", PreprocessOptions(chunk_size_words=40))["output_path"]
    tok = train_tokenizer(data, tmp_path / "tok", "bpe", vocab_size=400, min_frequency=1)["output_path"]
    model = train_language_model(LMTrainingParams(
        dataset_path=data, output_dir=str(tmp_path / "m"), init="scratch", tokenizer_path=tok, n_layer=1, n_embd=32,
        n_head=2, max_steps=2, batch_size=2, max_length=32, keep_checkpoints=False))["model_path"]

    trained_on, _ = load_corpus(data, None, 0.1)
    fresh = "Glaciers carve deep valleys as they move slowly downhill under their own enormous weight over centuries."
    probe = tmp_path / "probe.jsonl"
    probe.write_text("\n".join(json.dumps({"text": t}) for t in [trained_on[0], fresh, trained_on[1] + " Indeed."]))
    check = evaluate_language_model(model, str(probe), max_length=32, max_batches=1)["leakage_check"]
    assert check["status"] == "failed" and check["exact"] == 1 and check["near"] == 1
    assert check["examples"] == ["text 0", "text 2"]

    clean = tmp_path / "clean.jsonl"
    clean.write_text(json.dumps({"text": fresh}))
    assert evaluate_language_model(model, str(clean), max_length=32, max_batches=1)["leakage_check"]["status"] == "passed"

    refused = evaluate_language_model(model, str(clean), max_length=32, max_batches=1, may_read=lambda path: False)
    assert refused["leakage_check"]["status"] == "not_run" and "may read" in refused["leakage_check"]["method"]

    (tmp_path / "m" / "training_summary.json").unlink()
    gone = evaluate_language_model(model, str(clean), max_length=32, max_batches=1)["leakage_check"]
    assert gone["status"] == "not_run" and "no training record" in gone["method"]


def test_the_evaluation_step_reads_training_data_only_where_a_step_may(tmp_path, monkeypatch):
    from backend.common.job_models import EvaluationJob
    from backend.core.features.stages.evaluation import _may_read
    from backend.core.platform.config import settings

    may_read = _may_read(EvaluationJob())
    assert may_read(str(settings.RUNTIME_PATH / "data" / "train.csv"))
    assert not may_read("/etc/passwd")
    monkeypatch.setattr(settings, "INPUT_PATH_ROOTS", [tmp_path])
    assert may_read(str(tmp_path / "train.csv"))
