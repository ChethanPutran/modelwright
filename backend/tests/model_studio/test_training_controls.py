"""Training controls (ISS-0002): optimizer, schedule, precision, checkpoints, resume and early stopping."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import (
    CHECKPOINT_FILE,
    GraphTrainingError,
    GraphTrainingParams,
    train_graph,
)


def _package() -> dict[str, Any]:
    template = get_template("mlp_regressor")
    assert template is not None
    return copy.deepcopy(template["package"])


def _data(path: Path, rows: int = 200) -> Path:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, 16)).astype(np.float32)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["price"] = x[:, 0] * 2.0 - x[:, 1]
    frame.to_csv(path, index=False)
    return path


def _params(tmp_path: Path, **extra: Any) -> GraphTrainingParams:
    base: dict[str, Any] = {
        "package": _package(),
        "dataset_path": str(_data(tmp_path / "d.csv")),
        "output_dir": str(tmp_path / "out"),
        "batch_size": 32,
        "num_epochs": 6,
        "early_stopping_patience": 0,
    }
    base.update(extra)
    return GraphTrainingParams(**base)


def test_stopped_graph_run_keeps_a_checkpoint_and_resumes(tmp_path: Path) -> None:
    calls = {"n": 0}

    def stop_after_two_epochs() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] > 10 else None  # 5 batches per epoch (160 train rows / 32)

    first = train_graph(_params(tmp_path), RunHooks(control=stop_after_two_epochs))
    assert first["stopped_early"] is True
    checkpoint = tmp_path / "out" / CHECKPOINT_FILE
    assert checkpoint.exists() and first["checkpoint"] == str(checkpoint)

    resumed = train_graph(_params(tmp_path, output_dir=str(tmp_path / "out2"), resume_from=str(tmp_path / "out")))
    assert resumed["resumed_from"] == str(checkpoint)
    assert resumed["stopped_early"] is False
    assert [r["epoch"] for r in resumed["history"]] == [1, 2, 3, 4, 5, 6]
    assert resumed["steps"] == 30
    assert not (tmp_path / "out2" / CHECKPOINT_FILE).exists()  # a finished run leaves no checkpoint


def test_completed_graph_run_removes_its_checkpoint(tmp_path: Path) -> None:
    result = train_graph(_params(tmp_path, num_epochs=2, scheduler="linear"))
    assert result["checkpoint"] == "" and result["resumed_from"] == ""
    assert not (tmp_path / "out" / CHECKPOINT_FILE).exists()


def test_resume_rejects_a_changed_graph(tmp_path: Path) -> None:
    calls = {"n": 0}

    def stop() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] > 5 else None

    train_graph(_params(tmp_path), RunHooks(control=stop))
    changed = _package()
    drop = next(n for n in changed["definitions"]["Model"]["nodes"] if n["id"] == "drop")
    drop["params"]["p"] = 0.3
    with pytest.raises(GraphTrainingError, match="different revision"):
        train_graph(
            _params(tmp_path, package=changed, output_dir=str(tmp_path / "o2"), resume_from=str(tmp_path / "out"))
        )


def test_resume_without_a_checkpoint_is_clear(tmp_path: Path) -> None:
    with pytest.raises(GraphTrainingError, match="No checkpoint"):
        train_graph(_params(tmp_path, resume_from=str(tmp_path / "missing")))


def test_graph_rejects_lm_only_optimizer(tmp_path: Path) -> None:
    with pytest.raises(GraphTrainingError, match="adafactor"):
        train_graph(_params(tmp_path, optimizer="adafactor"))


def test_catalog_shows_shared_controls_for_language_models() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    training = next(s for s in stage_catalog() if s["id"] == "training")
    fields = {f["key"]: f for f in training["fields"] + training.get("advancedFields", [])}
    for key in ("optimizer", "scheduler", "weight_decay", "grad_clip", "early_stopping_patience", "resume_from",
                "mixed_precision", "gradient_accumulation_steps", "ema_decay"):
        assert "showWhen" not in fields[key], key
    for key in ("warmup_ratio", "checkpoint_steps", "save_total_limit"):
        assert "graph" not in fields[key]["showWhen"]["model_type"], key
    assert {o["value"] for o in fields["scheduler"]["options"]} == {"cosine", "linear", "constant"}


def test_lm_precision_falls_back_on_cpu() -> None:
    from backend.core.engines.ml.modalities.text.trainer import _precision

    assert _precision("no", use_cpu=True) == ({}, None)
    flags, note = _precision("fp16", use_cpu=True)
    assert flags == {} and note is not None and "fp16" in note
    assert _precision("bf16", use_cpu=True)[0] == {"bf16": True}
