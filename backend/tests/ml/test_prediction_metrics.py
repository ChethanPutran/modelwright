"""ROUGE, ranking, box and mask metrics, and scoring a file of predictions (no model, no network)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from PIL import Image

from backend.api.schemas.evaluation import EvaluationReport
from backend.core.engines.ml.evaluation.detection import detection_metrics
from backend.core.engines.ml.evaluation.predictions import PredictionsError, score_predictions
from backend.core.engines.ml.evaluation.ranking import average_precision, ranking_metrics
from backend.core.engines.ml.evaluation.rouge import rouge
from backend.core.engines.ml.evaluation.segmentation import IGNORED, segmentation_metrics
from backend.core.features.evaluation.reports import EvaluationReports
from backend.core.features.registry.store import RegistryStore
from backend.core.pipeline.engine.job_builder import build_job
from backend.core.pipeline.engine.run_store import RunStore


def _write(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_rouge_takes_the_best_reference() -> None:
    scores = rouge([["a dog", "the cat sat on the mat"]], ["the cat sat"])
    assert scores["rouge1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert scores["rouge_l"] == pytest.approx(scores["rouge1"])
    assert rouge([["same words here"]], ["same words here"]) == {"rouge1": 1.0, "rouge2": 1.0, "rouge_l": 1.0}


def test_ranking_scores_by_place() -> None:
    scores = ranking_metrics([["x", "a", "y", "b"], ["c"], ["d"]], [["a", "b"], {"c": 3}, []], k=2)
    assert scores["mrr"] == pytest.approx((0.5 + 1) / 2)  # the query without a relevant item is left out
    assert scores["map"] == pytest.approx(((1 / 2 + 2 / 4) / 2 + 1) / 2)
    assert scores["recall_at_k"] == pytest.approx(0.75)
    assert scores["precision_at_k"] == pytest.approx(0.5)
    first = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert scores["ndcg_at_k"] == pytest.approx((first + 1) / 2)
    with pytest.raises(ValueError, match="whole numbers"):
        ranking_metrics([["a"]], [{"a": 0.5}])


def test_average_precision_over_classes() -> None:
    scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]])
    assert average_precision(scores, np.array([0, 0, 1])) == pytest.approx(1.0)
    assert average_precision(scores, np.array([1, 0, 1])) < 1.0


def test_detection_average_precision_and_overlap() -> None:
    truth = [[{"label": "cat", "bbox": [0, 0, 10, 10]}], [{"label": "cat", "bbox": [20, 20, 10, 10]}]]
    perfect, _ = detection_metrics(truth, truth)
    assert perfect == {"box_map": 1.0, "box_map_50": 1.0, "box_iou": 1.0}
    half = [[{"label": "cat", "bbox": [0, 0, 10, 10], "score": 0.9}], []]
    scores, per_class = detection_metrics(half, truth)
    assert scores["box_map_50"] == pytest.approx(51 / 101)  # recall 0.5 reaches 51 of the 101 points
    assert per_class["cat"] == pytest.approx(scores["box_map"])
    loose, _ = detection_metrics([[{"label": "cat", "bbox": [0, 0, 10, 6]}], []], truth)
    assert loose["box_iou"] == pytest.approx(0.6) and loose["box_map"] < loose["box_map_50"]
    nothing, _ = detection_metrics([[], []], truth)
    assert nothing == {"box_map": 0.0, "box_map_50": 0.0, "box_iou": 0.0}


def test_segmentation_counts_pixels_and_leaves_ignored_ones_out() -> None:
    true = np.array([[0, 0, 1, 1], [0, 0, 1, IGNORED]], dtype=np.uint8)
    made = np.array([[0, 0, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    scores, per_class = segmentation_metrics([(made, true)])
    assert per_class == {"0": pytest.approx(4 / 5), "1": pytest.approx(2 / 3)}
    assert scores["mean_iou"] == pytest.approx((4 / 5 + 2 / 3) / 2)
    assert scores["pixel_accuracy"] == pytest.approx(6 / 7)


@pytest.mark.parametrize(
    ("rows", "task", "metric", "value"),
    [
        ([{"prediction": "the cat", "reference": ["the cat", "a cat"]}], "text_generation", "rouge_l", 1.0),
        ([{"scores": {"cat": 0.9, "dog": 0.1}, "reference": "cat"}], "classification", "accuracy", 1.0),
        ([{"ranked": ["a", "b"], "relevant": ["a"]}], "ranking", "mrr", 1.0),
        (
            [
                {
                    "prediction": [{"label": "c", "bbox": [0, 0, 4, 4]}],
                    "reference": [{"label": "c", "bbox": [0, 0, 4, 4]}],
                }
            ],
            "detection",
            "box_map",
            1.0,
        ),
    ],
)
def test_the_kind_of_a_predictions_file_is_told_by_its_fields(
    tmp_path: Path, rows: list[dict[str, Any]], task: str, metric: str, value: float
) -> None:
    path = _write(tmp_path / "predictions.jsonl", rows)
    result = score_predictions(path)
    assert result["task"] == task and result["metrics"][metric] == value
    assert result["metrics"]["evaluated_samples"] == len(rows)


def test_masks_are_read_beside_the_file_only(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    for name in ("made.png", "true.png"):
        Image.fromarray(np.eye(4, dtype=np.uint8)).save(folder / name)
    Image.fromarray(np.eye(4, dtype=np.uint8)).save(tmp_path / "outside.png")
    good = _write(folder / "good.jsonl", [{"predicted_mask": "made.png", "reference_mask": "true.png"}])
    assert score_predictions(good)["metrics"]["mean_iou"] == 1.0
    bad = _write(folder / "bad.jsonl", [{"predicted_mask": "../outside.png", "reference_mask": "true.png"}])
    with pytest.raises(PredictionsError, match="outside"):
        score_predictions(bad)


def test_other_data_is_not_a_predictions_file_and_mixed_rows_are_refused(tmp_path: Path) -> None:
    with pytest.raises(PredictionsError, match="not a predictions file"):
        score_predictions(_write(tmp_path / "texts.jsonl", [{"content": "a text"}]))
    with pytest.raises(PredictionsError, match="could not be read"):
        score_predictions(str(tmp_path / "missing.jsonl"))
    mixed = _write(tmp_path / "mixed.jsonl", [{"prediction": "a", "reference": "a"}, {"ranked": [], "relevant": []}])
    with pytest.raises(PredictionsError, match="Row 2"):
        score_predictions(mixed)


class _Runs:
    def __init__(self, report: str) -> None:
        self.report = report

    async def steps(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        when = "2027-01-02T10:00:00Z"
        outputs = {"report_path": self.report}
        return [{"job_id": "j1", "execution_id": "e1", "status": "completed", "outputs": outputs, "ended_at": when}]


def test_the_step_scores_a_predictions_file_without_a_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.core.features.stages import evaluation
    from backend.core.platform.config import settings

    monkeypatch.setattr(settings, "DATA_STORAGE_PATH", tmp_path / "data")
    rows = [{"ranked": ["b", "a"], "relevant": ["a"]}]
    job = build_job("evaluation", {"score_predictions": True, "criteria": "mrr >= 0.5", "ranking_k": 1})
    job.config.dataset_path = _write(tmp_path / "ranked.jsonl", rows)  # type: ignore[union-attr]
    result = asyncio.run(evaluation.EvaluationHandler().execute(job))  # type: ignore[arg-type]
    assert result["metrics"]["mrr"] == 0.5 and result["metrics"]["recall_at_k"] == 0.0
    assert result["summary"] == "NDCG@k 0.0, MRR 0.5, MAP 0.5 on 1 rows; criteria met"
    reports = EvaluationReports(cast(RunStore, _Runs(result["report_path"])), cast(RegistryStore, None))
    found = asyncio.run(reports.get("default", "j1"))
    EvaluationReport.model_validate(found)
    assert found["summary"]["task"] == "ranking" and found["summary"]["model_uri"] == ""
    assert [t["key"] for t in found["tiles"]][:3] == ["ndcg_at_k", "mrr", "map"]
