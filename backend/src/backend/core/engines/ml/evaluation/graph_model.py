"""Evaluate a model trained from a Model Studio graph on a table or an image folder.

When the dataset is the one the model was trained on (same resolved path and row count), only the held-out
validation rows are scored, using the training run's data seed; otherwise every row is scored.

For classifiers the result also lists every wrong prediction (``mistakes``: sample id, image file or row, true and
predicted class, confidence), most confident first, which the evaluation step stores beside its report.

A regression model trained on time-series windows (every feature a ``<column>__t-<k>`` lag, see
`tabular.data.is_window_table`) is a forecaster: its result adds sMAPE and MASE (``learning_task: forecasting``).
MASE's scale is the naive one-step error of the first target column over every row of the evaluated file in file order
(`naive_scale`), not only the scored rows: the validation rows are a random subset, so they are not a series.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.engines.ml.evaluation.diagnostics import MayRead
from backend.core.engines.ml.evaluation.estimator_model import evaluate_estimator_model
from backend.core.engines.ml.evaluation.metrics import plugin_metrics
from backend.core.engines.ml.evaluation.ranking import average_precision
from backend.core.engines.ml.evaluation.seq2seq import score_pairs
from backend.core.engines.ml.modalities.data import (
    DataError,
    frame_groups,
    labelled_records,
    recorded_split_seed,
    split_indices,
)
from backend.core.engines.ml.modalities.data import DataError as GraphTrainingError
from backend.core.engines.ml.modalities.image.data import image_files as _image_files
from backend.core.engines.ml.modalities.image.data import load_clips
from backend.core.engines.ml.modalities.tabular.data import TABULAR_SUFFIXES, is_window_table
from backend.core.engines.ml.modalities.tabular.data import read_table as _read_table
from backend.core.engines.ml.runtime import estimator_runtime, graph_runtime
from backend.core.engines.ml.runtime.records import CorpusError, image_opener, load_records
from backend.core.engines.ml.tasks.metrics import (
    classification_metrics,
    forecasting_metrics,
    mistakes,
    naive_scale,
    regression_metrics,
)

SAMPLES = 5
TRANSLATED = 64  # held-out pairs an encoder-decoder's samples are picked from


def _tabular(gm: graph_runtime.GraphModel, path: Path) -> tuple[np.ndarray, list[Any], Any]:
    """The feature array, the labels and the table itself (for slices and the leakage check)."""
    frame = _read_table(path)
    features = list(gm.spec.get("features") or [])
    targets = list(gm.spec.get("targets") or [gm.spec.get("target") or ""])
    missing = [c for c in [*features, *targets] if c not in frame.columns]
    if missing:
        raise GraphTrainingError(
            f"{path.name} lacks column(s) the model was trained with: {', '.join(map(str, missing[:8]))}"
        )
    if gm.kind == graph_runtime.TEXT_KIND:  # token ids from the text column, encoded as in training
        x = gm.text_array(frame[features[0]].fillna("").astype(str).tolist())
    else:
        x = gm.tabular_array(frame[features].to_numpy(dtype=np.float32).tolist())
    labels = frame[targets].to_numpy().tolist() if len(targets) > 1 else frame[targets[0]].tolist()
    return x, labels, frame


def _images(gm: graph_runtime.GraphModel, root: Path) -> tuple[np.ndarray, list[Any], list[str] | None]:
    """The images, their labels and their paths relative to ``root``; clips (``video_clips``) without paths."""
    from PIL import Image

    if gm.kind == "video_clips":
        try:
            x, y, spec = load_clips(root, tuple(int(v) for v in gm.spec["image_size"]))  # type: ignore[arg-type]
        except DataError as exc:
            raise GraphTrainingError(str(exc)) from exc
        return x, [spec.classes[i] for i in y], None

    items = _image_files(root)
    if not items:
        raise GraphTrainingError(f"{root} has no class folders with images")
    images = []
    for f, _ in items:
        with Image.open(f) as img:
            images.append(graph_runtime.image_array(img, gm.spec["image_size"]))
    return gm.normalise_images(np.stack(images)), [label for _, label in items], [f.relative_to(root).as_posix() for f, _ in items]


def _targets(gm: graph_runtime.GraphModel, labels: list[Any]) -> np.ndarray:
    if gm.task != "classification":
        try:
            return np.asarray(labels, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise GraphTrainingError(f"Regression needs a numeric target: {exc}") from exc
    index = {c: i for i, c in enumerate(gm.classes)}
    unknown = sorted({str(v) for v in labels} - index.keys())
    if unknown:
        raise GraphTrainingError(
            f"Labels the model was not trained on: {', '.join(unknown[:8])} (it knows {', '.join(gm.classes[:8])})"
        )
    return np.asarray([index[str(v)] for v in labels], dtype=np.int64)


def _image_diagnostics(
    gm: graph_runtime.GraphModel,
    path: Path,
    trained: dict[str, Any],
    files: list[str],
    y: Any,
    out: Any,
    train_files: list[str],
    may_read: MayRead | None,
) -> dict[str, Any]:
    """Slices and the leakage check of an image-folder classifier (``diagnostics.image_diagnostics``)."""
    from backend.core.engines.ml.evaluation.diagnostics import LEAKAGE_REFUSED, image_diagnostics

    true = [gm.classes[int(v)] for v in y.tolist()]
    pred = [gm.classes[int(v)] for v in out.argmax(dim=-1).tolist()]
    train_root = path
    if not train_files:  # evaluating another folder: compare with the folder the model was trained on
        trained_path = Path(str(trained.get("dataset_path") or ""))
        if trained_path.is_dir() and trained_path.resolve() != path.resolve():
            if may_read is not None and not may_read(str(trained_path)):
                return {**image_diagnostics(path, files, true, pred, path, []), "leakage_check": LEAKAGE_REFUSED}
            train_root = trained_path
            train_files = [
                f.relative_to(trained_path).as_posix() for f, _ in _image_files(trained_path)
            ]
    return image_diagnostics(path, files, true, pred, train_root, train_files)


def _table_diagnostics(
    gm: graph_runtime.GraphModel,
    path: Path,
    frame: Any,
    trained: dict[str, Any],
    held_out: list[int] | None,
    ids: list[int],
    y: Any,
    out: Any,
    may_read: MayRead | None,
) -> dict[str, Any]:
    """Slices and the leakage check of a table classifier (``diagnostics.table_diagnostics``)."""
    from backend.core.engines.ml.evaluation.diagnostics import (
        LEAKAGE_REFUSED,
        refused,
        table_diagnostics,
        training_table,
    )

    true = [gm.classes[int(v)] for v in y.tolist()]
    pred = [gm.classes[int(v)] for v in out.argmax(dim=-1).tolist()]
    targets = [str(t) for t in (gm.spec.get("targets") or [gm.spec.get("target") or ""])]
    train = training_table(frame, path, trained, held_out, may_read)
    found = table_diagnostics(frame, ids, true, pred, train, list(gm.spec.get("features") or []), targets)
    return {**found, "leakage_check": LEAKAGE_REFUSED} if refused(trained, path, may_read) else found


def evaluate_graph_model(
    model_path: str,
    dataset_path: str,
    report: Callable[[float, str], None] | None = None,
    may_read: MayRead | None = None,
) -> dict[str, Any]:
    """``may_read`` decides whether the training data the model's record names may be read for the leakage check
    (the evaluation step passes the platform's input-path rules); None reads it."""
    import torch

    if estimator_runtime.is_estimator_model(model_path):  # a scikit-learn estimator graph
        return evaluate_estimator_model(model_path, dataset_path, report, may_read)
    report = report or (lambda p, m: None)
    report(5, f"Loading graph model {model_path}")
    gm = graph_runtime.load(model_path)
    if gm.kind in graph_runtime.LM_KINDS:
        return evaluate_graph_language_model(gm, model_path, dataset_path, report)
    if gm.kind == graph_runtime.RECORDS_KIND:
        return evaluate_graph_records_model(gm, model_path, dataset_path, report)
    if gm.kind == graph_runtime.SEQ2SEQ_KIND:
        return evaluate_graph_seq2seq_model(gm, model_path, dataset_path, report)
    path = Path(dataset_path)
    report(15, f"Reading {path.name}")
    files: list[str] | None = None
    frame = None  # the evaluated table
    if path.is_dir():
        x, labels, files = _images(gm, path)
    elif path.suffix.lower() in TABULAR_SUFFIXES and path.is_file():
        x, labels, frame = _tabular(gm, path)
    else:
        raise GraphTrainingError(f"Dataset not found or not supported: {path} (CSV, Parquet, JSONL or an image folder)")

    forecasting = gm.kind == "tabular" and gm.task != "classification" and is_window_table(gm.spec.get("features") or [])
    scale = naive_scale(_targets(gm, labels).reshape(len(labels), -1)[:, 0]) if forecasting else 0.0

    trained = graph_runtime.training_metrics(model_path)
    split = "all"
    train_files: list[str] = []  # the images the model trained on, for the leakage check
    ids = list(range(len(x)))  # a sample's id: its row number, or its image's place in the folder listing
    held_out: list[int] | None = None  # the scored rows, when they are the training table's validation split
    if trained.get("dataset_path") == str(path.resolve()) and trained.get("dataset_rows") == len(x):
        groups = frame_groups(path, files) if files and gm.spec.get("video") else None  # clips held out whole
        val_idx, _ = split_indices(len(x), float(trained.get("validation_split", 0)), recorded_split_seed(trained), groups)
        if len(val_idx):
            x, labels, split = x[val_idx], [labels[i] for i in val_idx], "validation"
            ids = [int(i) for i in val_idx]
            held_out = ids
            if files:
                held = set(ids)
                train_files = [f for i, f in enumerate(files) if i not in held]
            files = [files[i] for i in ids] if files else None
    y = torch.from_numpy(_targets(gm, labels))

    noun = {"image_folder": "images", "video_clips": "clips"}.get(gm.kind, "rows")
    report(30, f"Scoring {len(x)} {noun} ({split})")
    started = time.perf_counter()
    out = gm.forward(x)
    seconds = time.perf_counter() - started
    details: dict[str, Any] = {}
    if gm.task == "classification":
        metrics, details = classification_metrics(out, y, gm.classes)
        metrics["average_precision"] = round(average_precision(out.float().numpy(), y.numpy()), 4)
        details["mistakes"] = mistakes(out, y, gm.classes, ids, files)
        if files:
            details.update(_image_diagnostics(gm, path, trained, files, y, out, train_files, may_read))
        elif frame is not None:
            details.update(_table_diagnostics(gm, path, frame, trained, held_out, ids, y, out, may_read))
    elif forecasting:
        metrics = forecasting_metrics(out, y, scale)
    else:
        metrics = regression_metrics(out, y)
    metrics.update(plugin_metrics("forecasting" if forecasting else gm.task, out, y))
    metrics.update({"evaluated_samples": len(x), "samples_per_second": round(len(x) / max(seconds, 1e-6), 1)})

    report(90, "Collecting sample predictions")
    shown = gm.predictions(out[:SAMPLES])
    samples = [
        {"target": labels[i] if gm.task == "classification" else y[i].tolist(), **shown[i]} for i in range(len(shown))
    ]
    return {
        "metrics": metrics,
        **details,
        "samples": samples,
        "task": gm.task,
        "learning_task": "forecasting" if forecasting else gm.task,
        **({"mase_scale": round(scale, 6)} if forecasting else {}),
        "classes": gm.classes,
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": split,
        "sample_unit": noun,
        "model_format": graph_runtime.FORMAT,
        "optimization": gm.info.get("format"),
    }


def evaluate_graph_records_model(
    gm: graph_runtime.GraphModel, model_path: str, dataset_path: str, report: Callable[[float, str], None]
) -> dict[str, Any]:
    """A model with several named inputs on records: each input read from its field as in training; the held-out
    records when the dataset is the one it trained on."""
    import torch

    report(15, f"Reading {Path(dataset_path).name}")
    try:
        target = str(gm.spec.get("target_field") or "label")
        records = labelled_records(dataset_path, target)
        if any(target not in r for r in records):
            raise GraphTrainingError(f"Every record needs the target field '{target}'")
        trained = graph_runtime.training_metrics(model_path)
        split = "all"
        if trained.get("dataset_path") == str(Path(dataset_path).resolve()) and trained.get("dataset_rows") == len(records):
            val_idx, _ = split_indices(len(records), float(trained.get("validation_split", 0)), recorded_split_seed(trained))
            if len(val_idx):
                records, split = [records[int(i)] for i in val_idx], "validation"
        labels = [r[target] for r in records]
        arrays = gm.record_arrays(records, image_opener(dataset_path))
    except (CorpusError, graph_runtime.GraphInputError) as exc:
        raise GraphTrainingError(str(exc)) from exc
    per_node = gm.spec.get("level") == graph_runtime.NODE_LEVEL
    counts = gm.node_counts(records) if per_node else []
    if per_node:  # from here on every node is one answer
        if any(not isinstance(v, list) or len(v) != n for v, n in zip(labels, counts, strict=True)):
            raise GraphTrainingError(f"'{target}' must hold one label for each node of its graph")
        labels = [v for value in labels for v in value]
    y = torch.from_numpy(_targets(gm, labels))
    report(30, f"Scoring {len(records)} records ({split})")
    started = time.perf_counter()
    out = gm.forward_inputs(arrays)
    seconds = time.perf_counter() - started
    if per_node:
        out = torch.cat([o[:n] for o, n in zip(out, counts, strict=True)])
    if gm.task == "classification":
        metrics, details = classification_metrics(out, y, gm.classes)
    else:
        metrics, details = regression_metrics(out, y), {}
    metrics.update(plugin_metrics(gm.task, out, y))
    metrics.update({"evaluated_samples": len(labels), "samples_per_second": round(len(records) / max(seconds, 1e-6), 1)})
    shown = gm.predictions(out[:SAMPLES])
    samples = [{"target": labels[i], **shown[i]} for i in range(len(shown))]
    return {
        "metrics": metrics,
        **details,
        "samples": samples,
        "task": gm.task,
        "learning_task": gm.task,
        "classes": gm.classes,
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": split,
        "model_format": graph_runtime.FORMAT,
        "optimization": gm.info.get("format"),
    }


def _asked(record: dict[str, Any], inputs: list[dict[str, Any]]) -> dict[str, str]:
    """What a sample shows of its sources: the source text alone, or the picture's or video's file and the text beside it."""
    texts = [str(record[i["field"]]) for i in inputs if i["encoding"] == graph_runtime.TEXT]
    if len(inputs) == 1 and texts:
        return {"source": texts[0]}
    pictures = [str(record[i["field"]]) for i in inputs if i["encoding"] in (graph_runtime.IMAGE, graph_runtime.CLIP)]
    return {**({"image": pictures[0]} if pictures else {}), **({"prompt": " ".join(texts)} if texts else {})}


def evaluate_graph_seq2seq_model(
    gm: graph_runtime.GraphModel, model_path: str, dataset_path: str, report: Callable[[float, str], None]
) -> dict[str, Any]:
    """An encoder-decoder graph on records of its sources and a target text: teacher-forced loss and perplexity, greedy
    BLEU and exact match, on the held-out records when the dataset is the one it trained on."""
    import torch

    report(15, f"Reading {Path(dataset_path).name}")
    inputs = graph_runtime.source_inputs(gm.spec)
    target = str(gm.spec.get("target_field") or "target")
    needed = [*(str(i["field"]) for i in inputs), target]
    try:
        records = [r for r in load_records(dataset_path) if all(r.get(name) is not None for name in needed)]
    except CorpusError as exc:
        raise GraphTrainingError(str(exc)) from exc
    if not records:
        raise GraphTrainingError(f"No records with {' and '.join(repr(n) for n in needed)} in {dataset_path}")
    trained = graph_runtime.training_metrics(model_path)
    split = "all"
    if trained.get("dataset_path") == str(Path(dataset_path).resolve()) and trained.get("dataset_rows") == len(records):
        val_idx, _ = split_indices(len(records), float(trained.get("validation_split", 0)), recorded_split_seed(trained))
        if len(val_idx):
            records, split = [records[int(i)] for i in val_idx], "validation"
    targets = [str(r[target]) for r in records]
    opener = image_opener(dataset_path)
    try:
        arrays = graph_runtime.source_arrays(gm.codec, records, gm.spec, opener)
    except (CorpusError, graph_runtime.GraphInputError) as exc:
        raise GraphTrainingError(str(exc)) from exc
    report(30, f"Scoring {len(records)} pairs ({split})")
    started = time.perf_counter()
    dec, labels = (torch.from_numpy(x) for x in graph_runtime.target_arrays(gm.codec, targets, gm.spec))
    metrics = score_pairs(
        gm.model, [torch.from_numpy(x) for x in arrays], dec, labels, targets, gm.codec, gm.spec, gm.device
    )
    seconds = time.perf_counter() - started
    metrics.update({"evaluated_samples": len(records), "samples_per_second": round(len(records) / max(seconds, 1e-6), 1)})
    samples = [
        {**_asked(r, inputs), "target": t, **answer, "exact": answer["output"].strip() == t.strip()}
        for r, t, answer in zip(records, targets, gm.answer(records[:TRANSLATED], opener), strict=False)
    ]
    samples.sort(key=lambda sample: bool(sample["exact"]))  # the wrong ones first, they say the most
    return {
        "metrics": metrics,
        "samples": samples[:SAMPLES],
        "task": "seq2seq",
        "learning_task": "seq2seq",
        "classes": [],
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": split,
        "model_format": graph_runtime.FORMAT,
        "optimization": gm.info.get("format"),
    }


def evaluate_graph_language_model(
    gm: graph_runtime.GraphModel, model_path: str, dataset_path: str, report: Callable[[float, str], None]
) -> dict[str, Any]:
    """Perplexity, loss and token accuracy of a graph language model on a text corpus, cut into windows as in
    training; the windows training held out when the corpus is the one it trained on, else all of them."""
    from backend.core.engines.ml.modalities.text.codec import codec_of_model  # text models only
    from backend.core.engines.ml.modalities.text.corpus import load_texts
    from backend.core.engines.ml.modalities.text.windows import MASK_RATE, score_windows, split_windows, token_windows

    causal = gm.kind == "language_model"
    report(15, f"Reading {Path(dataset_path).name}")
    codec = codec_of_model(model_path, gm.spec)
    texts = load_texts(dataset_path)
    if not texts:
        raise GraphTrainingError(f"No texts found in {dataset_path}")
    windows = token_windows(codec, texts, int(gm.spec["block_size"]) + int(causal))
    trained = graph_runtime.training_metrics(model_path)
    seed = recorded_split_seed(trained)
    split = "all"
    if trained.get("dataset_path") == str(Path(dataset_path).resolve()) and trained.get("dataset_rows") == len(windows):
        _, val_idx = split_windows(len(windows), float(trained.get("validation_split", 0)), seed)
        if len(val_idx):
            windows, split = windows[val_idx], "validation"
    report(30, f"Scoring {len(windows)} windows ({split})")
    started = time.perf_counter()
    scores = score_windows(
        gm.model, windows, causal, codec, seed, float(gm.spec.get("mask_rate", MASK_RATE)), gm.device
    )
    seconds = time.perf_counter() - started
    metrics = {k: round(v, 6) if isinstance(v, float) else v for k, v in scores.items()}
    metrics.update({"evaluated_samples": len(windows), "samples_per_second": round(len(windows) / max(seconds, 1e-6), 1)})
    samples: list[dict[str, Any]] = []
    if causal:
        report(90, "Generating sample continuations")
        for text in texts[:SAMPLES]:
            prompt = text[: max(1, len(text) // 4)]
            samples.append(gm.generate(prompt, max_new_tokens=20, temperature=0))
    return {
        "metrics": metrics,
        "samples": samples,
        "task": str(gm.spec.get("task") or ("language_modeling" if causal else "masked_language_modeling")),
        "learning_task": str(gm.spec.get("task") or "language_modeling"),
        "classes": [],
        "model_path": model_path,
        "dataset_path": dataset_path,
        "split": split,
        "model_format": graph_runtime.FORMAT,
        "optimization": gm.info.get("format"),
    }


def headline(result: dict[str, Any]) -> str:
    """One line for the run summary."""
    m = result["metrics"]
    if result["task"] == "seq2seq" and "wer" in m:
        return (
            f"word error rate {round(m['wer'], 4)}, exact match {round(m['exact_match'], 4)} on "
            f"{m['evaluated_samples']} {result['split']} recordings"
        )
    if result["task"] == "seq2seq":
        return (
            f"BLEU {round(m['bleu'], 4)}, exact match {round(m['exact_match'], 4)}, perplexity {round(m['perplexity'], 3)} "
            f"on {m['evaluated_samples']} {result['split']} pairs"
        )
    if "perplexity" in m:
        return (
            f"perplexity {m['perplexity']}, token accuracy {m['token_accuracy']} on "
            f"{m['evaluated_samples']} {result['split']} windows"
        )
    if result["task"] == "clustering":
        return f"{m['clusters_used']} clusters, silhouette {m.get('silhouette', 'n/a')} on {m['evaluated_samples']} rows"
    if result["task"] == "embedding":
        return f"{m['n_features_out']} output features on {m['evaluated_samples']} rows"
    where = f"{m['evaluated_samples']} {result['split']} samples"
    if result["task"] == "classification":
        return f"accuracy {m['accuracy']}, macro F1 {m['macro_f1']} on {where}"
    extra = "".join(f", {label} {m[key]}" for key, label in (("smape", "sMAPE"), ("mase", "MASE")) if key in m)
    return f"R² {m['r2']}, RMSE {m['rmse']}{extra} on {where}"
