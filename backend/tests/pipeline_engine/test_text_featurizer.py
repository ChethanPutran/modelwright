"""D22 §6.3: tokenization is a fitted featurizer: the text featurize step fits a tokenizer on the train split only."""

from __future__ import annotations

import json
from pathlib import Path

from backend.common.enums import NodeType
from backend.common.job_models import TrainingJob
from backend.core.engines.ml.modalities import MODALITIES
from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig
from backend.core.engines.runs.models import Pipeline, PipelineEdge, PipelineNode
from backend.core.pipeline.engine.artifact_resolver import resolve_job_inputs
from backend.core.platform.storage.contracts import contract_of


def _corpus(tmp_path: Path) -> Path:
    folder = tmp_path / "corpus"
    folder.mkdir()
    train = [{"text": "alpha beta gamma delta alpha beta gamma " * 4} for _ in range(30)]
    valid = [{"text": "zzyzx qqqqq zzyzx qqqqq " * 4} for _ in range(5)]
    (folder / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train))
    (folder / "validation.jsonl").write_text("\n".join(json.dumps(r) for r in valid))
    return folder


def test_the_text_featurizer_fits_on_the_train_split_only(tmp_path: Path) -> None:
    featurize = MODALITIES.get("text").featurize
    assert featurize is not None
    data = _corpus(tmp_path)
    result = featurize(str(data), tmp_path / "out", FeaturizeConfig(modality="text", vocab_size=400, min_frequency=1))
    assert result["output_path"] == str(data)  # the data passes through unchanged
    assert result["stats"]["fit_on"] == "train"
    vocab = json.loads((Path(result["tokenizer_path"]) / "tokenizer.json").read_text())["model"]["vocab"]
    merged = [t for t in vocab if len(t) > 3]  # tokens made by merges, not the byte alphabet
    assert any("alph" in t for t in merged) and not any("zz" in t or "qq" in t for t in merged)  # train split only
    contract = contract_of(Path(result["tokenizer_path"]), "tokenizer")
    assert contract is not None and contract["vocab_size"] > 0 and contract["vocab_sha256"]


def test_a_training_step_after_a_featurize_step_gets_its_tokenizer() -> None:
    job = TrainingJob()
    p = Pipeline(name="p")
    feat = PipelineNode(id="f", name="Featurize", type=NodeType.FEATURIZE, job=None)
    p.add_node(feat)
    p.add_node(PipelineNode(id="t", name="Train", type=NodeType.MODEL_TRAINING, job=job))
    p.add_edge(PipelineEdge(source="f", target="t"))
    feat.metadata["output"] = {"output_path": "/d/corpus", "tokenizer_path": "/m/tok"}
    resolved = resolve_job_inputs(job, p, "t")
    assert resolved["config.tokenizer_path"] == "/m/tok" and resolved["dataset_config.dataset_path"] == "/d/corpus"
