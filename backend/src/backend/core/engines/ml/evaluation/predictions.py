"""Score a file of predictions against its references, whichever model or program made them.

The file is JSON lines (or a JSON list), every row of one kind, told apart by its fields:

    text            {"prediction": "...", "reference": "..." or ["...", "..."]}
                    with a judge model also {"prompt": "...", "prediction": "..."}, with or without a reference
    classification  {"scores": {"cat": 0.9, "dog": 0.1}, "reference": "cat"}
    ranking         {"ranked": ["d3", "d1"], "relevant": ["d1"] or {"d1": 3}}
    detection       {"prediction": [{"label", "bbox", "score"}], "reference": [{"label", "bbox"}]}  (one image a row)
    segmentation    {"predicted_mask": "made/a.png", "reference_mask": "true/a.png"}  (paths beside the file)

A folder with ``generated/`` and ``reference/`` picture folders inside is scored by FID (``fid.py``).

Plain functions: no FastAPI or pipeline-engine imports.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.evaluation.captioning import bleu
from backend.core.engines.ml.evaluation.detection import detection_metrics
from backend.core.engines.ml.evaluation.fid import FidError, frechet_inception_distance, picture_files
from backend.core.engines.ml.evaluation.judges import JudgeError, Judging
from backend.core.engines.ml.evaluation.ranking import average_precision, ranking_metrics
from backend.core.engines.ml.evaluation.rouge import rouge
from backend.core.engines.ml.evaluation.segmentation import segmentation_metrics
from backend.core.engines.ml.tasks.metrics import classification_scores

PREDICTION_SUFFIXES = (".jsonl", ".json")
BOX_VALUES = 4
SAMPLES = 5


class PredictionsError(ValueError):
    """The predictions file cannot be scored."""


def kind_of(row: Any) -> str | None:
    """The kind of predictions a row holds, or None when it is not a prediction row."""
    if not isinstance(row, Mapping):
        return None
    if "predicted_mask" in row and "reference_mask" in row:
        return "segmentation"
    if "ranked" in row and "relevant" in row:
        return "ranking"
    if "reference" not in row:
        return "text" if isinstance(row.get("prompt"), str) and isinstance(row.get("prediction"), str) else None
    if isinstance(row.get("scores"), Mapping):
        return "classification"
    prediction = row.get("prediction")
    if isinstance(prediction, str):
        return "text"
    if isinstance(prediction, list) and isinstance(row["reference"], list):
        return "detection"
    return None


def _read(path: Path) -> list[Any]:
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            rows = json.loads(text)
            if not isinstance(rows, list):
                raise PredictionsError(f"{path.name} must hold a list of rows")
            return rows
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PredictionsError(f"{path.name} could not be read: {exc}") from exc


def _text(rows: list[dict[str, Any]], folder: Path, k: int) -> dict[str, Any]:
    hypotheses = [str(r["prediction"]) for r in rows]
    references = _references(rows)
    if references is None:
        return {"metrics": {}}
    exact = sum(h.strip() in {x.strip() for x in refs} for h, refs in zip(hypotheses, references, strict=True))
    metrics = {"bleu": bleu(references, hypotheses), **rouge(references, hypotheses), "exact_match": exact / len(rows)}
    return {"metrics": metrics}


def _references(rows: list[dict[str, Any]]) -> list[list[str]] | None:
    """The reference answers of text rows; None when no row has one."""
    if not any("reference" in r for r in rows):
        return None
    if not all("reference" in r for r in rows):
        raise PredictionsError("Either every text row has a reference, or none does")
    return [[str(x) for x in ref] if isinstance(ref := r["reference"], list) else [str(ref)] for r in rows]


def _judged(rows: list[dict[str, Any]], judging: Judging) -> dict[str, float]:
    missing = next((n for n, row in enumerate(rows, 1) if not isinstance(row.get("prompt"), str)), None)
    if missing is not None:
        raise PredictionsError(f"Row {missing}: a judge model needs the prompt each prediction answers")
    references = _references(rows)
    try:
        metrics, ratings = judging.score(
            [r["prompt"] for r in rows],
            [str(r["prediction"]) for r in rows],
            None if references is None else [refs[0] if refs else "" for refs in references],
        )
    except JudgeError as exc:
        raise PredictionsError(str(exc)) from exc
    for row, rating in zip(rows, ratings, strict=True):
        row["judge_score"] = round(rating, 4)
    return metrics


def _classification(rows: list[dict[str, Any]], folder: Path, k: int) -> dict[str, Any]:
    import torch

    classes = sorted({str(label) for r in rows for label in r["scores"]} | {str(r["reference"]) for r in rows})
    index = {c: i for i, c in enumerate(classes)}
    scores = np.array([[float(r["scores"].get(c, 0.0)) for c in classes] for r in rows])
    true = np.array([index[str(r["reference"])] for r in rows])
    metrics, per_class, confusion = classification_scores(
        torch.from_numpy(scores.argmax(1)), torch.from_numpy(true), classes
    )
    metrics["average_precision"] = average_precision(scores, true)
    return {
        "metrics": metrics,
        "per_class": per_class,
        "confusion_matrix": {"labels": classes, "matrix": confusion.tolist()},
        "classes": classes,
    }


def _ranking(rows: list[dict[str, Any]], folder: Path, k: int) -> dict[str, Any]:
    return {"metrics": ranking_metrics([r["ranked"] for r in rows], [r["relevant"] for r in rows], k), "k": k}


def _detection(rows: list[dict[str, Any]], folder: Path, k: int) -> dict[str, Any]:
    for number, row in enumerate(rows, 1):
        for box in (*row["prediction"], *row["reference"]):
            if not isinstance(box, Mapping) or "label" not in box or len(box.get("bbox") or []) != BOX_VALUES:
                raise PredictionsError(f"Row {number}: a box needs a label and a bbox of [x, y, width, height]")
    metrics, per_class = detection_metrics([r["prediction"] for r in rows], [r["reference"] for r in rows])
    return {"metrics": metrics, "class_scores": per_class, "sample_unit": "images"}


def _mask(folder: Path, name: str) -> np.ndarray:
    from PIL import Image

    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise PredictionsError(f"The mask {name!r} lies outside the folder of the predictions file")
    try:
        with Image.open(path) as image:
            mask = np.asarray(image)
    except OSError as exc:
        raise PredictionsError(f"The mask {name!r} could not be read: {exc}") from exc
    if mask.ndim != 2:  # noqa: PLR2004 (height x width of class numbers)
        raise PredictionsError(f"The mask {name!r} must be a single-channel image of class numbers")
    return mask.astype(np.uint8)


def _segmentation(rows: list[dict[str, Any]], folder: Path, k: int) -> dict[str, Any]:
    def pairs() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for row in rows:
            yield _mask(folder, str(row["predicted_mask"])), _mask(folder, str(row["reference_mask"]))

    metrics, per_class = segmentation_metrics(pairs())
    return {"metrics": metrics, "class_scores": per_class, "sample_unit": "images"}


SCORERS: dict[str, Callable[[list[dict[str, Any]], Path, int], dict[str, Any]]] = {
    "text": _text,
    "classification": _classification,
    "ranking": _ranking,
    "detection": _detection,
    "segmentation": _segmentation,
}
TASKS = {"text": "text_generation", "images": "image_generation"}  # the report's task name, where it is not the kind's own


def _pictures(folder: Path) -> dict[str, Any]:
    generated, reference = folder / "generated", folder / "reference"
    if not generated.is_dir() or not reference.is_dir():
        raise PredictionsError(f"{folder.name} needs a 'generated' and a 'reference' folder of pictures")
    try:
        fid = frechet_inception_distance(generated, reference)
    except FidError as exc:
        raise PredictionsError(str(exc)) from exc
    return {"metrics": {"fid": fid}, "sample_unit": "images", "count": len(picture_files(generated))}


def _score_rows(
    path: Path, ranking_k: int, report: Callable[[float, str], None], judging: Judging | None
) -> tuple[dict[str, Any], str, list[Any]]:
    rows = _read(path)
    kind = kind_of(rows[0]) if rows else None
    if kind is None:
        raise PredictionsError(
            f"{path.name} is not a predictions file: each row needs prediction and reference (or ranked and relevant, "
            "or predicted_mask and reference_mask)"
        )
    odd = next((n for n, row in enumerate(rows, 1) if kind_of(row) != kind), None)
    if odd is not None:
        raise PredictionsError(f"Row {odd} of {path.name} is not a {kind} row like the first")
    report(30, f"Scoring {len(rows)} {kind} predictions")
    try:
        result = SCORERS[kind](rows, path.parent, ranking_k)
    except PredictionsError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise PredictionsError(f"{path.name} could not be scored: {exc}") from exc
    if judging is not None:
        if kind != "text":
            raise PredictionsError(f"A judge model judges text predictions, not {kind} ones")
        report(60, f"The judge model {judging.model} is reading the answers")
        result["metrics"].update(_judged(rows, judging))
    elif not result["metrics"]:
        raise PredictionsError("Text predictions without a reference need a judge model")
    return result, kind, rows


def score_predictions(
    dataset_path: str,
    ranking_k: int = 10,
    report: Callable[[float, str], None] | None = None,
    judging: Judging | None = None,
) -> dict[str, Any]:
    """Metrics of a predictions file, in the shape of the other evaluations' results."""
    report = report or (lambda p, m: None)
    path = Path(dataset_path)
    report(10, f"Reading {path.name}")
    if path.is_dir():
        if judging is not None:
            raise PredictionsError("A judge model judges text predictions, not pictures")
        report(30, "Comparing the generated pictures with the reference ones")
        result, kind = _pictures(path), "images"
        count, samples = result.pop("count"), []
    else:
        result, kind, rows = _score_rows(path, ranking_k, report, judging)
        count, samples = len(rows), rows[:SAMPLES]
    result["metrics"] = {name: round(float(value), 6) for name, value in result["metrics"].items()}
    result["metrics"]["evaluated_samples"] = count
    return {
        "task": TASKS.get(kind, kind),
        "learning_task": TASKS.get(kind, kind),
        "sample_unit": "rows",
        "samples": samples,
        "classes": [],
        "model_path": "",
        "dataset_path": dataset_path,
        "split": "all",
        **result,
    }
