"""Load and run a model trained from a Model Studio estimator graph (``model_format: mgir-sklearn``).

Standalone like ``graph_runtime.py``: it imports numpy, scikit-learn and skops, never ``backend`` (the deployment image
copies this file and ``graph_runtime.py`` next to its server). A trained model folder holds ``model.skops`` (the fitted
scikit-learn pipeline), ``model.py`` (the generated code), ``spec.json`` (features, classes, task, the model's hash) and
``metrics.json``.

Trust boundary. The model is written in the skops format, which stores a type name and data, never code to execute,
and is loaded only after two checks: the file's SHA-256 equals the one recorded in ``spec.json`` at training time, and
every type skops reports as outside its default trusted set belongs to scikit-learn, numpy, scipy, xgboost or
lightgbm, or is an ``OrderedDict``. Anything else is refused. A folder that did not come from this platform's trainer is not loaded
(CLAUDE.md: never load untrusted pickles; the same rule applies to ``joblib``, which is not used here).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:  # the deployment image ships graph_runtime.py as a top-level module next to this file
    from graph_runtime import GraphInputError
except ImportError:  # inside the platform
    from backend.core.engines.ml.runtime.graph_runtime import GraphInputError

FORMAT = "mgir-sklearn"
MODEL_FILE = "model.skops"
SPEC_FILE = "spec.json"
GENERATED_FILE = "model.py"
OPTIMIZATION_FILE = "optimization.json"
ALLOWED_PREFIXES = ("sklearn.", "numpy.", "scipy.", "xgboost.", "lightgbm.")
ALLOWED_TYPES = ("collections.OrderedDict",)  # plain data in LightGBM's models; by exact name, not the whole module
PROBA_FLOOR = 1e-12


def is_estimator_model(path: str | Path) -> bool:
    spec = Path(path) / SPEC_FILE
    if not spec.is_file():
        return False
    try:
        return bool(json.loads(spec.read_text(encoding="utf-8")).get("format") == FORMAT)
    except (OSError, ValueError):
        return False


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model(model: Any, path: Path) -> str:
    """Write the fitted pipeline in skops format; returns its SHA-256 for ``spec.json``."""
    from skops.io import dump

    dump(model, path)
    return file_sha256(path)


def load_model(path: Path, expected_sha256: str = "") -> Any:
    """Load a skops file after the integrity and type checks of the module docstring."""
    from skops.io import get_untrusted_types, load

    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise GraphInputError(f"{path.name} does not match the hash recorded at training time; it was changed")
    untrusted = list(get_untrusted_types(file=path))
    foreign = [t for t in untrusted if t not in ALLOWED_TYPES and not t.startswith(ALLOWED_PREFIXES)]
    if foreign:
        raise GraphInputError(f"{path.name} contains types this platform does not trust: {', '.join(foreign[:5])}")
    try:
        return load(path, trusted=untrusted)
    except ImportError as exc:  # a boosting model where its library is not installed
        raise GraphInputError(
            f"This model needs the package {exc.name or exc}: install or enable the Boosting plugin on the Plugins screen"
        ) from exc


class EstimatorModel:
    """A fitted estimator pipeline behind the interface evaluation, batch inference and the server use."""

    def __init__(self, model: Any, spec: dict[str, Any], info: dict[str, Any], directory: Path) -> None:
        self.model = model
        self.spec = spec
        self.info = info
        self.directory = directory

    @property
    def task(self) -> str:
        return str(self.spec.get("task", "regression"))

    @property
    def classes(self) -> list[str]:
        return list(self.spec.get("classes") or [])

    @property
    def kind(self) -> str:
        return "tabular"

    def parameters(self) -> int:
        return int(self.spec.get("fitted_size", 0))

    def example_input(self, batch: int = 1) -> np.ndarray:
        return np.zeros((batch, len(self.spec.get("features") or [])), dtype=np.float32)

    def tabular_array(self, rows: Sequence[Any]) -> np.ndarray:
        """Rows as dicts keyed by feature name, or as lists in feature order (no scaling: the pipeline does it)."""
        features = list(self.spec.get("features") or [])
        out = np.empty((len(rows), len(features)), dtype=np.float32)
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                missing = [f for f in features if f not in row]
                if missing:
                    raise GraphInputError(f"Row {i} is missing feature(s): {', '.join(missing[:8])}")
                values = [row[f] for f in features]
            else:
                values = list(row)
                if len(values) != len(features):
                    raise GraphInputError(f"Row {i} has {len(values)} values; the model needs {len(features)}")
            try:
                out[i] = np.asarray(values, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise GraphInputError(f"Row {i} has a non-numeric value: {exc}") from exc
        if np.isnan(out).any():
            raise GraphInputError("Inputs contain missing values")
        return out

    def image_array(self, images: Sequence[Any]) -> np.ndarray:
        raise GraphInputError("This model takes table rows, not images")

    def forward(self, x: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        """Classification: log-probabilities [N, classes] (softmax gives the probabilities back); regression: values
        [N]; clustering: cluster index [N]; embedding: the transformed features [N, k]."""
        steps = self.model.steps
        final = steps[-1][1]
        outs = []
        for start in range(0, len(x), batch_size):
            chunk = x[start : start + batch_size]
            features = self.model[:-1].transform(chunk) if len(steps) > 1 else chunk
            if self.task == "classification":
                outs.append(np.log(np.clip(final.predict_proba(features), PROBA_FLOOR, 1.0)))
            elif self.task == "embedding":
                outs.append(np.asarray(final.transform(features)))
            else:
                outs.append(np.asarray(final.predict(features)))
        return np.concatenate(outs) if outs else np.empty(0)

    def predictions(self, outputs: Any, top_k: int = 3) -> list[dict[str, Any]]:
        out = np.asarray(outputs)
        if self.task == "classification":
            probs = np.exp(out - out.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            k = max(1, min(top_k, probs.shape[-1]))
            result = []
            for row in probs:
                top = np.argsort(-row)[:k]
                result.append(
                    {
                        "label": self.classes[int(top[0])],
                        "score": round(float(row[top[0]]), 6),
                        "top": [{"label": self.classes[int(i)], "score": round(float(row[i]), 6)} for i in top],
                    }
                )
            return result
        if self.task == "clustering":
            return [{"cluster": int(v)} for v in out]
        if self.task == "embedding":
            return [{"values": [float(v) for v in row]} for row in out]
        return [{"value": float(v)} for v in out.reshape(len(out), -1)[:, 0]]

    def predict_rows(self, rows: Sequence[Any], top_k: int = 3) -> list[dict[str, Any]]:
        return self.predictions(self.forward(self.tabular_array(rows)), top_k)

    def predict_images(self, images: Sequence[Any], top_k: int = 3) -> list[dict[str, Any]]:
        raise GraphInputError("This model takes table rows, not images")


def load(model_dir: str | Path) -> EstimatorModel:
    directory = Path(model_dir)
    if not is_estimator_model(directory):
        raise GraphInputError(
            f"{directory} is not a Model Studio estimator model (no {SPEC_FILE} with format {FORMAT})"
        )
    spec = json.loads((directory / SPEC_FILE).read_text(encoding="utf-8"))
    info_file = directory / OPTIMIZATION_FILE
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.is_file() else {}
    model = load_model(directory / MODEL_FILE, str(spec.get("model_sha256", "")))
    return EstimatorModel(model, spec, info, directory)
