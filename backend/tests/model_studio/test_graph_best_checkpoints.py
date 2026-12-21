"""Best-k checkpoint retention for graph training (ISS-0508): epoch copies, ranking, pruning and resume."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.training.retention import RetentionPolicy
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import (
    CHECKPOINT_FILE,
    EPOCH_CHECKPOINTS_DIR,
    GraphTrainingParams,
    train_graph,
)
from backend.core.features.checkpoints.apply import apply_retention
from backend.core.pipeline.engine.metric_series import METRIC_SERIES_KEY
from backend.core.pipeline.engine.rerun import checkpoint_output_dir
from backend.core.pipeline.engine.run_insights import scan_checkpoints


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
        "num_epochs": 4,
        "early_stopping_patience": 0,
    }
    base.update(extra)
    return GraphTrainingParams(**base)


def _copies(out: Path) -> list[str]:
    folder = out / EPOCH_CHECKPOINTS_DIR
    return sorted(p.name for p in folder.glob("checkpoint-*")) if folder.is_dir() else []  # not the retention ledger


def test_each_checkpoint_is_copied_by_step_and_announced(tmp_path: Path) -> None:
    saved: list[int] = []
    result = train_graph(
        _params(tmp_path, keep_epoch_checkpoints=True),
        RunHooks(checkpoint_saved=lambda: saved.append(len(_copies(tmp_path / "out")))),
    )
    assert saved == [1, 2, 3, 4]
    assert _copies(tmp_path / "out") == [f"checkpoint-{n}" for n in (10, 15, 20, 5)]  # 5 batches an epoch
    epochs = [
        torch.load(tmp_path / "out" / EPOCH_CHECKPOINTS_DIR / f"checkpoint-{n}" / CHECKPOINT_FILE, weights_only=True)[
            "epoch"
        ]
        for n in (5, 10, 15, 20)
    ]
    assert epochs == [1, 2, 3, 4]
    assert not (tmp_path / "out" / CHECKPOINT_FILE).exists()  # the resume point still goes when the run completes
    assert result["checkpoint"] == ""


def test_no_copies_without_best_k(tmp_path: Path) -> None:
    train_graph(_params(tmp_path, num_epochs=2))
    assert _copies(tmp_path / "out") == []


def _series(losses: list[float]) -> list[dict[str, Any]]:
    return [{"step": 5 * (i + 1), "epoch": i + 1, "val_loss": v} for i, v in enumerate(losses)]


def test_retention_keeps_the_best_copies_and_never_the_resume_point(tmp_path: Path) -> None:
    train_graph(_params(tmp_path, keep_epoch_checkpoints=True, keep_checkpoint=True))
    out = tmp_path / "out"
    series = _series([0.9, 0.3, 0.5, 0.4])
    policy = RetentionPolicy(keep_best=2, metric="val_loss", mode="min", keep_last=False)
    pruned = apply_retention(out, series, policy, keep_newest=False)
    assert sorted(p["step"] for p in pruned) == [5, 15]
    assert _copies(out) == ["checkpoint-10", "checkpoint-20"]
    assert (out / CHECKPOINT_FILE).exists()  # the trainer's resume point is not ranked
    listed = scan_checkpoints({"outputs": {"output_path": str(out)}, METRIC_SERIES_KEY: series})
    copies = {c["id"]: c for c in listed if c["id"] != "ck_graph"}
    assert {c: (v["epoch"], v["metrics"]["val_loss"], v["promotable"]) for c, v in copies.items()} == {
        "ck_10": (2, 0.3, False),
        "ck_20": (4, 0.4, False),
    }


def test_resuming_from_a_kept_copy_continues_from_its_epoch(tmp_path: Path) -> None:
    train_graph(_params(tmp_path, keep_epoch_checkpoints=True))
    out = tmp_path / "out"
    listed = scan_checkpoints({"outputs": {"output_path": str(out)}, METRIC_SERIES_KEY: _series([0.5, 0.4, 0.3, 0.2])})
    second = next(c for c in listed if c["id"] == "ck_10")
    resume = checkpoint_output_dir(second)
    assert resume == str(out / EPOCH_CHECKPOINTS_DIR / "checkpoint-10")
    more = train_graph(_params(tmp_path, output_dir=str(tmp_path / "o2"), resume_from=resume))
    assert more["resumed_from"].endswith(f"checkpoint-10/{CHECKPOINT_FILE}")
    assert [r["epoch"] for r in more["history"]] == [1, 2, 3, 4]
    assert more["steps"] == 20


@pytest.mark.asyncio
async def test_the_training_step_keeps_its_best_graph_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.common.job_models import TrainingJob
    from backend.core.engines.model_studio.mgir import ModelPackage
    from backend.core.engines.model_studio.store import ModelGraphStore
    from backend.core.features.stages.training import TrainingHandler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    saved = ModelGraphStore(tmp_path / "models" / "graphs").create(ModelPackage.model_validate(_package()))
    job = TrainingJob()
    job.train_model_config.model_type = "graph"
    job.dataset_config.dataset_path = str(_data(tmp_path / "d.csv"))
    job.config.model_graph = saved["id"]
    job.config.num_epochs = 5
    job.config.checkpoint_retention = "step"
    job.config.keep_best = 2
    job.config.keep_best_metric = "val_loss"

    await TrainingHandler().execute(job)

    out = Path(job.config.output_model_path)
    kept = _copies(out)
    assert len(kept) == 2
    series = job.metadata[METRIC_SERIES_KEY]
    losses = {int(p["step"]): p["val_loss"] for p in series if "val_loss" in p}
    best_two = sorted(losses, key=losses.__getitem__)[:2]
    assert sorted(kept) == sorted(f"checkpoint-{s}" for s in best_two)
    assert not (out / CHECKPOINT_FILE).exists()
