"""Training Model Studio graphs on tabular data and image folders (no downloads, CPU, a few seconds)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.trainer import GraphTrainingError, GraphTrainingParams, load_trained, train_graph


def _package(template_id: str) -> dict[str, Any]:
    template = get_template(template_id)
    assert template is not None
    return copy.deepcopy(template["package"])


def _node(package: dict[str, Any], node_id: str) -> dict[str, Any]:
    return next(n for n in package["definitions"]["Model"]["nodes"] if n["id"] == node_id)


def _regression_csv(path: Path, rows: int = 400) -> Path:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, 16)).astype(np.float32)
    y = x[:, 0] * 3.0 - x[:, 1] * 2.0 + 0.5 * x[:, 2] + rng.normal(scale=0.05, size=rows)
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame["price"] = y
    frame.to_csv(path, index=False)
    return path


def _classification_csv(path: Path, rows: int = 300) -> Path:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(rows, 16)).astype(np.float32)
    label = np.where(x[:, 0] + x[:, 1] > 0, "yes", "no")
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(16)])
    frame.insert(0, "label", label)  # target is not the last column
    frame.to_csv(path, index=False)
    return path


def test_tabular_regression_learns_and_saves_a_loadable_model(tmp_path: Path) -> None:
    data = _regression_csv(tmp_path / "data.csv")
    reports: list[tuple[float, str]] = []
    result = train_graph(
        GraphTrainingParams(
            package=_package("mlp_regressor"),
            dataset_path=str(data),
            output_dir=str(tmp_path / "out"),
            learning_rate=3e-3,
            num_epochs=15,
            early_stopping_patience=0,
        ),
        RunHooks(report=lambda p, m, metrics: reports.append((p, m))),
    )
    assert result["task"] == "regression"
    assert result["metrics"]["val_r2"] > 0.9
    assert {"model.py", "graph.json", "weights.safetensors", "spec.json", "metrics.json"} <= {
        p.name for p in (tmp_path / "out").iterdir()
    }
    assert all(0 <= p <= 100 for p, _ in reports) and reports[-1][0] == 100

    model, spec = load_trained(tmp_path / "out")
    frame = pd.read_csv(data)
    x = (frame[spec["features"]].to_numpy(np.float32) - np.array(spec["mean"])) / np.array(spec["std"])
    with torch.no_grad():
        pred = model(torch.tensor(x, dtype=torch.float32)).reshape(-1).numpy()
    assert np.mean((pred - frame["price"].to_numpy()) ** 2) < 0.5


def test_tabular_classification_with_named_target_column(tmp_path: Path) -> None:
    package = _package("mlp_regressor")
    _node(package, "head")["params"]["out_features"] = 2
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(_classification_csv(tmp_path / "d.csv")),
            output_dir=str(tmp_path / "out"),
            target_column="label",
            learning_rate=3e-3,
            num_epochs=10,
        )
    )
    assert result["task"] == "classification"
    assert result["classes"] == ["no", "yes"]
    assert result["metrics"]["val_accuracy"] > 0.85


def test_image_folder_classification(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    for name, channel in (("red", 0), ("blue", 2)):
        (tmp_path / "imgs" / name).mkdir(parents=True)
        for i in range(12):
            arr = rng.integers(0, 60, size=(20, 20, 3), dtype=np.uint8)
            arr[..., channel] = 220
            Image.fromarray(arr).save(tmp_path / "imgs" / name / f"{i}.png")
    package = _package("small_resnet_cnn")
    _node(package, "head")["params"]["out_features"] = 2
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(tmp_path / "imgs"),
            output_dir=str(tmp_path / "out"),
            batch_size=8,
            num_epochs=4,
            learning_rate=3e-3,
        )
    )
    assert result["data_kind"] == "image_folder"
    assert result["classes"] == ["blue", "red"]
    spec = json.loads((tmp_path / "out" / "spec.json").read_text())
    assert spec["image_size"] == [3, 32, 32]  # symbolic H/W take their example size
    assert result["metrics"]["val_accuracy"] >= 0.8


def test_stop_keeps_the_model_and_marks_it(tmp_path: Path) -> None:
    calls = {"n": 0}

    def control() -> str | None:
        calls["n"] += 1
        return "stopped" if calls["n"] > 3 else None

    result = train_graph(
        GraphTrainingParams(
            package=_package("mlp_regressor"),
            dataset_path=str(_regression_csv(tmp_path / "d.csv")),
            output_dir=str(tmp_path / "out"),
            batch_size=16,
            num_epochs=50,
        ),
        RunHooks(control=control),
    )
    assert result["stopped_early"] is True
    assert result["steps"] == 3
    assert (tmp_path / "out" / "weights.safetensors").exists()


def test_feature_count_mismatch_explains_the_fix(tmp_path: Path) -> None:
    frame = pd.DataFrame(np.ones((10, 5)), columns=list("abcde"))
    frame.to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(GraphTrainingError, match=r"4 feature columns.*\[B, 4\]"):
        train_graph(
            GraphTrainingParams(
                package=_package("mlp_regressor"),
                dataset_path=str(tmp_path / "d.csv"),
                output_dir=str(tmp_path / "out"),
            )
        )


def test_class_count_mismatch_names_the_layer_size(tmp_path: Path) -> None:
    with pytest.raises(GraphTrainingError, match="output size to 2"):
        train_graph(
            GraphTrainingParams(
                package=_package("mlp_regressor"),
                dataset_path=str(_classification_csv(tmp_path / "d.csv")),
                output_dir=str(tmp_path / "out"),
                target_column="label",
            )
        )


def test_invalid_graph_is_rejected(tmp_path: Path) -> None:
    package = _package("mlp_regressor")
    _node(package, "fc2")["params"]["in_features"] = 7
    with pytest.raises(GraphTrainingError, match="error"):
        train_graph(
            GraphTrainingParams(
                package=package, dataset_path=str(_regression_csv(tmp_path / "d.csv")), output_dir=str(tmp_path / "out")
            )
        )


@pytest.mark.asyncio
async def test_training_handler_trains_a_saved_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.common.job_models import TrainingJob
    from backend.core.engines.model_studio.mgir import ModelPackage
    from backend.core.engines.model_studio.store import ModelGraphStore
    from backend.core.features.stages.training import TrainingHandler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    saved = ModelGraphStore(tmp_path / "models" / "graphs").create(
        ModelPackage.model_validate(_package("mlp_regressor"))
    )
    job = TrainingJob()
    job.train_model_config.model_type = "graph"
    job.dataset_config.dataset_path = str(_regression_csv(tmp_path / "d.csv"))
    job.config.model_graph = saved["id"]
    job.config.num_epochs = 2
    job.config.learning_rate = 3e-3

    result = await TrainingHandler().execute(job)

    assert result["success"] and result["model_graph"] == saved["id"]
    assert result["graph_revision"] == saved["revision"]
    assert "regression graph model" in result["summary"]
    assert Path(job.config.output_model_path, "weights.safetensors").exists()


@pytest.mark.asyncio
async def test_training_handler_keeps_the_checkpoint_when_the_step_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.common.job_models import TrainingJob
    from backend.core.engines.model_studio.mgir import ModelPackage
    from backend.core.engines.model_studio.store import ModelGraphStore
    from backend.core.engines.model_studio.trainer import CHECKPOINT_FILE
    from backend.core.features.stages.training import TrainingHandler
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "MODEL_STORAGE_PATH", tmp_path / "models")
    saved = ModelGraphStore(tmp_path / "models" / "graphs").create(
        ModelPackage.model_validate(_package("mlp_regressor"))
    )
    job = TrainingJob()
    job.train_model_config.model_type = "graph"
    job.dataset_config.dataset_path = str(_regression_csv(tmp_path / "d.csv"))
    job.config.model_graph = saved["id"]
    job.config.num_epochs = 3
    job.config.checkpoint_every_epochs = 2
    job.config.checkpoint_retention = "step"
    job.config.keep_last = True

    result = await TrainingHandler().execute(job)

    checkpoint = Path(job.config.output_model_path, CHECKPOINT_FILE)
    assert checkpoint.exists() and result["checkpoint"] == str(checkpoint)
    assert torch.load(checkpoint, weights_only=True)["epoch"] == 3


def test_training_catalog_offers_graphs_with_conditional_fields() -> None:
    from backend.core.pipeline.engine.stage_catalog import stage_catalog

    stage = next(s for s in stage_catalog() if s["id"] == "training")
    fields = {f["key"]: f for f in stage["fields"] + stage["advancedFields"]}
    assert "graph" in [o["value"] for o in fields["model_type"]["options"] if not o.get("disabled")]
    assert fields["model_graph"]["optionsUrl"] == "/model-graphs"
    assert fields["model_graph"]["showWhen"] == {"model_type": ["graph"]}
    assert fields["n_layer"]["showWhen"] == {"model_type": ["gpt", "bert"]}
    assert "showWhen" not in fields["dataset_path"]


def _with_objective(
    package: dict[str, Any], loss: str, pred: list[Any], target: dict[str, Any], params: dict[str, Any] | None = None
) -> dict[str, Any]:
    package["definitions"]["Objective"] = {
        "inputs": [{"name": "pred", "type": {"dtype": "float32", "shape": pred}}, {"name": "target", "type": target}],
        "outputs": [{"name": "loss"}],
        "nodes": [{"id": "loss_fn", "op": loss, "params": params or {}}],
        "edges": [
            {"src": "$in:pred", "dst": "loss_fn:pred"},
            {"src": "$in:target", "dst": "loss_fn:target"},
            {"src": "loss_fn:out", "dst": "$out:loss"},
        ],
    }
    package["submodels"]["objective"] = {"definition": "Objective"}
    return package


def test_objective_graph_replaces_the_default_loss(tmp_path: Path) -> None:
    package = _package("mlp_regressor")
    _node(package, "head")["params"]["out_features"] = 2
    _with_objective(
        package, "core.loss.CrossEntropy@1", ["B", 2], {"dtype": "int64", "shape": ["B"]}, {"label_smoothing": 0.1}
    )
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(_classification_csv(tmp_path / "d.csv")),
            output_dir=str(tmp_path / "out"),
            target_column="label",
            learning_rate=3e-3,
            num_epochs=8,
        )
    )
    assert result["objective"] == "Objective"
    assert result["metrics"]["val_accuracy"] > 0.85
    assert "nn.CrossEntropyLoss(label_smoothing=0.1)" in (tmp_path / "out" / "objective.py").read_text()


def test_regression_objective_with_column_targets(tmp_path: Path) -> None:
    package = _with_objective(
        _package("mlp_regressor"), "core.loss.Huber@1", ["B", 1], {"dtype": "float32", "shape": ["B", 1]}
    )
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(_regression_csv(tmp_path / "d.csv")),
            output_dir=str(tmp_path / "out"),
            learning_rate=3e-3,
            num_epochs=10,
        )
    )
    assert result["objective"] == "Objective" and result["metrics"]["val_r2"] > 0.8


def test_objective_target_type_must_fit_the_task(tmp_path: Path) -> None:
    package = _with_objective(
        _package("mlp_regressor"), "core.loss.CrossEntropy@1", ["B", 1], {"dtype": "int64", "shape": ["B"]}
    )
    with pytest.raises(GraphTrainingError, match="target input is int64"):
        train_graph(
            GraphTrainingParams(
                package=package, dataset_path=str(_regression_csv(tmp_path / "d.csv")), output_dir=str(tmp_path / "out")
            )
        )


def test_objective_outputs_after_the_loss_are_logged_as_metrics(tmp_path: Path) -> None:
    package = _package("mlp_regressor")
    _node(package, "head")["params"]["out_features"] = 2
    _with_objective(package, "core.loss.CrossEntropy@1", ["B", 2], {"dtype": "int64", "shape": ["B"]})
    objective = package["definitions"]["Objective"]
    objective["outputs"].append({"name": "hit_rate"})
    objective["nodes"].append({"id": "acc", "op": "pack.metric.Accuracy@1", "params": {}})
    objective["edges"] += [
        {"src": "$in:pred", "dst": "acc:pred"},
        {"src": "$in:target", "dst": "acc:target"},
        {"src": "acc:out", "dst": "$out:hit_rate"},
    ]
    result = train_graph(
        GraphTrainingParams(
            package=package,
            dataset_path=str(_classification_csv(tmp_path / "d.csv")),
            output_dir=str(tmp_path / "out"),
            target_column="label",
            learning_rate=3e-3,
            num_epochs=6,
        )
    )
    metrics = result["metrics"]
    # The graph's accuracy output computes the same thing as the built-in accuracy metric.
    assert metrics["val_hit_rate"] == pytest.approx(metrics["val_accuracy"], abs=1e-6)


def test_objective_metric_outputs_must_be_scalars(tmp_path: Path) -> None:
    package = _package("mlp_regressor")
    _with_objective(package, "core.loss.MSE@1", ["B", 1], {"dtype": "float32", "shape": ["B", 1]})
    objective = package["definitions"]["Objective"]
    objective["outputs"].append({"name": "per_row"})
    objective["edges"].append({"src": "$in:pred", "dst": "$out:per_row"})
    with pytest.raises(GraphTrainingError, match="per_row"):
        train_graph(
            GraphTrainingParams(
                package=package,
                dataset_path=str(_regression_csv(tmp_path / "d.csv")),
                output_dir=str(tmp_path / "out"),
                num_epochs=1,
            )
        )


def test_a_graph_run_stops_when_its_validation_target_is_met(tmp_path: Path) -> None:
    """D22 §4.6: ``target_metric`` stops training at the first epoch whose validation metric reaches the target."""

    def run(out: str, **target: Any) -> dict[str, Any]:
        package = _package("mlp_regressor")
        _node(package, "head")["params"]["out_features"] = 2
        return train_graph(
            GraphTrainingParams(
                package=package,
                dataset_path=str(_classification_csv(tmp_path / f"{out}.csv")),
                output_dir=str(tmp_path / out),
                target_column="label",
                learning_rate=3e-3,
                num_epochs=10,
                early_stopping_patience=0,
                **target,
            )
        )

    hit = run("hit", target_metric="val_accuracy", target_op=">=", target_value=0.0)
    assert hit["target_met"] is True and hit["stop_reason"] == "target_met" and hit["epochs"] == 1
    miss = run("miss", target_metric="val_accuracy", target_op=">=", target_value=1.01)
    assert miss["target_met"] is False and miss["stop_reason"] == "budget_exhausted" and miss["epochs"] == 10
    assert run("none")["stop_reason"] == "completed"


def test_a_featurize_step_fits_statistics_on_the_train_split_and_the_trainer_reads_them(tmp_path: Path) -> None:
    """D22 §6.3: tabular normalisation is a fitted featurizer; training uses its file instead of fitting its own."""
    import json

    from backend.core.engines.ml.modalities import MODALITIES
    from backend.core.engines.ml.modalities.featurize_config import FeaturizeConfig

    featurize = MODALITIES.get("tabular").featurize
    assert featurize is not None
    csv = _classification_csv(tmp_path / "data.csv")
    fitted = featurize(str(csv), tmp_path / "stats", FeaturizeConfig(modality="tabular", target_column="label"))
    stats = json.loads(Path(fitted["normalization_path"]).read_text())
    assert fitted["output_path"] == str(csv) and stats["fit_on"] == "train" and stats["rows_held_out"] > 0
    assert len(stats["mean"]) == len(stats["features"]) == len(stats["std"])

    def train(out: str) -> dict[str, Any]:
        package = _package("mlp_regressor")
        _node(package, "head")["params"]["out_features"] = 2
        return train_graph(
            GraphTrainingParams(
                package=package, dataset_path=str(csv), output_dir=str(tmp_path / out), target_column="label",
                num_epochs=1, normalization_path=fitted["normalization_path"],
            )
        )

    train("m")
    spec = json.loads((tmp_path / "m" / "spec.json").read_text())
    assert spec["mean"] == pytest.approx(stats["mean"], rel=1e-5)  # the model carries the featurizer's numbers

    stats["features"] = ["other"]
    Path(fitted["normalization_path"]).write_text(json.dumps(stats))
    with pytest.raises(GraphTrainingError, match="other feature columns"):
        train("m2")
