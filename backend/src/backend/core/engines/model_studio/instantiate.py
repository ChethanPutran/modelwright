"""A starter template sized for a dataset (d21 "TaskWizard", step "Create"): the package POST /model-graphs takes.

What is read from the dataset (never guessed):

- the number of classes: the class folders of an image folder, or the distinct values of a ``label`` column (CSV);
- the number of input features of a table: its numeric columns other than the target;
- for a forecaster, the shape of the featurize stage's windows: the series (channels) and window length from the
  ``<column>__t-<k>`` columns, and the forecast steps from ``target__h1..hN`` (one with a single ``target`` column).

The template's head (the Linear feeding the first output) gets that many outputs and the first Linear of a tabular
template that many inputs. A count that cannot be read and is not given leaves the template's value and says so in
a diagnostic. The result is validated; nothing is saved.
"""

from __future__ import annotations

import copy
import csv
import re
from pathlib import Path
from typing import Any

from backend.core.engines.ml.modalities.timeseries.windows import LAG_FEATURE, TARGET
from backend.core.engines.model_studio.mgir import ModelPackage
from backend.core.engines.model_studio.templates import get_template
from backend.core.engines.model_studio.validator import analyze, report

LINEAR = "core.nn.Linear@1"
LABEL_COLUMNS = ("label", "labels", "class", "target", "y")
MAX_ROWS_READ = 100_000
MAX_CLASSES = 10_000
TABLE_RANK = 2  # a table input is [B, features]
SUMMARY_KEYS = ("parameters", "weights_bytes", "training_bytes_estimate", "batch_example")
FORECASTING = "forecasting"
RESHAPE = "core.tensor.reshape@1"
TCN = "pack.temporal.TCNBlock@1"
STEP_TARGET = re.compile(rf"^{TARGET}__h\d+$")


class TemplateNotFoundError(LookupError):
    """No template with that id."""


class TemplateFitError(ValueError):
    """The request cannot be honoured (a template that has no task, a bad class count)."""


def _csv_file(path: Path) -> Path | None:
    if path.is_file():
        return path if path.suffix.lower() == ".csv" else None
    return next(iter(sorted(path.rglob("*.csv"))), None)


def _table_facts(path: Path, target: str | None = None) -> dict[str, Any]:
    """Classes of the label column and the numeric feature columns of a CSV (first rows only); the ``target`` column
    (a regression target) is not a feature."""
    file = _csv_file(path)
    if file is None:
        return {}
    with file.open(encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        label = next((c for c in columns if c.strip().lower() in LABEL_COLUMNS), None)
        values: set[str] = set()
        numeric = dict.fromkeys(columns, True)
        for i, row in enumerate(reader):
            if i >= MAX_ROWS_READ:
                break
            if label is not None and len(values) <= MAX_CLASSES:
                values.add(row.get(label) or "")
            for column in columns:
                if numeric[column] and not _is_number(row.get(column)):
                    numeric[column] = False
    features = [c for c in columns if numeric[c] and c != label and c != target]
    return {"classes": len(values) if label is not None else None, "features": len(features), "label": label}


def window_facts(meta: dict[str, Any]) -> dict[str, int] | None:
    """``channels``, ``window`` and ``steps`` of a featurized window table (its header only); None for other data."""
    path = Path(str(meta.get("path") or ""))
    file = _csv_file(path) if path.exists() else None
    if file is None:
        return None
    with file.open(encoding="utf-8", errors="replace", newline="") as f:
        columns = next(csv.reader(f), [])
    lags = [c for c in columns if LAG_FEATURE.match(c)]
    series = list(dict.fromkeys(c.rsplit("__t-", 1)[0] for c in lags))
    steps = sum(1 for c in columns if STEP_TARGET.match(c)) or (1 if TARGET in columns else 0)
    if not series or not steps or len(lags) % len(series):
        return None
    return {"channels": len(series), "window": len(lags) // len(series), "steps": steps}


def _size_forecaster(
    definition: dict[str, Any], meta: dict[str, Any], head: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Fit the reshape, the first TCN block, the input and the head to the windows; a note when they are unreadable."""
    facts = window_facts(meta)
    if facts is None:
        message = (
            "The dataset is not a featurized window table (<column>__t-<k> columns); the template keeps one series, "
            "a window of its default length and one forecast step. Run the featurize stage on the series first."
        )
        return [_note("W-FIT-002", message, None)]
    channels, window = facts["channels"], facts["window"]
    nodes = definition.get("nodes") or []
    reshape = next((n for n in nodes if n["op"] == RESHAPE), None)
    if reshape is not None:
        reshape["params"]["shape"] = [channels, window]
    first = next((n for n in nodes if n["op"] == TCN), None)
    if first is not None:
        first["params"]["in_channels"] = channels
    for port in definition.get("inputs") or []:
        shape = (port.get("type") or {}).get("shape")
        if isinstance(shape, list) and len(shape) == TABLE_RANK:
            shape[1] = channels * window
    if head is not None:
        head["params"]["out_features"] = facts["steps"]
    return []


def _is_number(value: str | None) -> bool:
    if value is None or value == "":
        return True  # a missing value does not make a column non-numeric
    try:
        float(value)
    except ValueError:
        return False
    return True


def dataset_facts(meta: dict[str, Any], target: str | None = None) -> dict[str, Any]:
    """What the template can be sized from: ``classes`` and ``features`` (None when unknown); ``target`` names the
    column to predict, which is not an input feature."""
    path = Path(str(meta.get("path") or ""))
    if not path.exists():
        return {"classes": None, "features": None}
    if meta.get("kind") in ("image_folder", "video_folder") and path.is_dir():
        return {
            "classes": sum(1 for d in path.iterdir() if d.is_dir() and not d.name.startswith(".")),
            "features": None,
        }
    if meta.get("kind") in ("table", "time_series"):
        facts = _table_facts(path, target)
        return {"classes": facts.get("classes"), "features": facts.get("features")}
    return {"classes": None, "features": None}


def _head(definition: dict[str, Any]) -> dict[str, Any] | None:
    outputs = definition.get("outputs") or []
    if not outputs:
        return None
    wanted = f"$out:{outputs[0]['name']}"
    source = next((e["src"].split(":", 1)[0] for e in definition.get("edges") or [] if e["dst"] == wanted), None)
    return next((n for n in definition.get("nodes") or [] if n["id"] == source and n["op"] == LINEAR), None)


def instantiate(
    template_id: str,
    dataset: dict[str, Any],
    task_id: str,
    num_classes: int | None,
    name: str | None,
    size: str | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """InstantiatedModel: the template's package sized for ``dataset``, with the validator summary and diagnostics.
    ``target`` is the column to predict (left out of the input features)."""
    template = get_template(template_id)
    if template is None:
        raise TemplateNotFoundError(f"No template {template_id!r}; see GET /model-studio/templates")
    if template["task_id"] not in (None, task_id):
        raise TemplateFitError(f"Template {template_id!r} is for {template['task_id']}, not {task_id}")
    if size is not None:
        raise TemplateFitError(f"Template {template_id!r} has no size options; leave size empty")
    if num_classes is not None and not 1 <= num_classes <= MAX_CLASSES:
        raise TemplateFitError(f"num_classes must be between 1 and {MAX_CLASSES}")
    package = copy.deepcopy(template["package"])
    if name:
        package["name"] = name[:100]
    sub = package["submodels"].get("model") or next(iter(package["submodels"].values()))
    definition = package["definitions"][sub["definition"]]
    facts = dataset_facts(dataset, target)
    notes: list[dict[str, Any]] = []
    head = _head(definition)
    width = 1 if task_id == "regression" else num_classes or facts["classes"]
    if task_id == FORECASTING:
        notes += _size_forecaster(definition, dataset, head)
    elif head is not None and width:
        head["params"]["out_features"] = int(width)
    elif head is not None and task_id != "regression":
        kept = head["params"].get("out_features")
        message = f"The number of classes could not be read from the dataset; the head keeps {kept}. Set num_classes."
        notes.append(_note("W-FIT-001", message, head["id"]))
    if template["modality"] == "tabular":
        first = next((n for n in definition.get("nodes") or [] if n["op"] == LINEAR), None)
        if first is not None and facts["features"]:
            first["params"]["in_features"] = int(facts["features"])
            for port in definition.get("inputs") or []:
                shape = (port.get("type") or {}).get("shape")
                if isinstance(shape, list) and len(shape) == TABLE_RANK:
                    shape[1] = int(facts["features"])
    analysis = analyze(ModelPackage.model_validate(package))
    result = report(analysis)
    return {
        "package": package,
        "summary": {k: result["summary"].get(k) for k in SUMMARY_KEYS},
        "diagnostics": notes + result["diagnostics"],
    }


def _note(code: str, message: str, node: str | None) -> dict[str, Any]:
    return {"code": code, "message": message, "severity": "warning", "node": node}
