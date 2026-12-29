"""Standalone project export of a model graph (d12 §9): generated model, plain PyTorch training, self-test.

The project has no dependency on the platform: ``pip install -e .`` then ``python -m <pkg>.train --data ...``.
"""

from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from dataclasses import fields
from pathlib import Path
from string import Template
from typing import Any

from backend.core.engines.model_studio.codegen import CodegenError, generate
from backend.core.engines.model_studio.config import GENERATOR_VERSION
from backend.core.engines.model_studio.mgir import ModelPackage, content_hash
from backend.core.engines.model_studio.shapes import INTEGRAL
from backend.core.engines.model_studio.trainer import (
    OBJECTIVE_SUBMODEL,
    GraphTrainingError,
    GraphTrainingParams,
    _check_graph,
    _load_objective,
)
from backend.core.engines.model_studio.validator import GRAPH_IN, analyze

logger = logging.getLogger(__name__)

TEMPLATES = Path(__file__).with_name("project_template")
# Training settings carried into configs/recipe.json, with the platform trainer's defaults.
RECIPE_FIELDS = (
    "task",
    "target_column",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "num_epochs",
    "scheduler",
    "grad_clip",
    "early_stopping_patience",
    "validation_split",
    "seed",
    "data_seed",
    "device",
)

DEFAULT_LOSS = """    if task == "classification":
        return torch.nn.CrossEntropyLoss()

    class RegressionLoss(torch.nn.Module):
        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.mse_loss(logits.reshape(-1), target.float())

    return RegressionLoss()"""

OBJECTIVE_LOSS = """    from .objective import build_objective

    objective = build_objective()

    class ObjectiveLoss(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.objective = objective

        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            t = target if task == "classification" else target.float()
            if t.dim() < $rank:
                t = t.unsqueeze(-1)
            return self.objective(logits, t)

    return ObjectiveLoss()"""


TRAIN_SECTION = """## Train

```bash
python -m {pkg}.train --data path/to/table.csv --target-column label
python -m {pkg}.train --data path/to/image_folder --num-epochs 20
```

A table (CSV, Parquet, JSONL) gives numeric feature columns and a target (the last column by default). An image folder
has one sub-folder per class. The defaults come from `configs/recipe.json`, and every key there is also a flag. The
loss is {loss}. `runs/latest/` receives `model.pt` (the best state dict), `spec.json` (classes and feature
normalisation) and `history.json`.
"""


def package_name(name: str) -> str:
    """A Python package name from the graph name."""
    snake = re.sub(r"[^0-9a-zA-Z]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)).strip("_").lower()
    if not snake or not snake[0].isalpha():
        snake = f"model_{snake}".rstrip("_")
    return snake


def default_recipe() -> dict[str, Any]:
    defaults = {f.name: f.default for f in fields(GraphTrainingParams)}
    return {k: defaults[k] for k in RECIPE_FIELDS}


def _torch_pin() -> str:
    import torch

    return str(torch.__version__).split("+", 1)[0]


def export_project(package: ModelPackage, overrides: dict[str, Any] | None = None) -> tuple[str, bytes]:
    """Return (zip file name, zip bytes) of the standalone project."""
    a = analyze(package)
    if any(c.category == "estimator" for c in a.components.values()):
        raise ValueError(
            "Project export writes a PyTorch training script; estimator graphs (scikit-learn) are not exported yet. "
            "Use the generated code (Code tab) instead."
        )
    try:
        generated = generate(a)
    except CodegenError as exc:
        raise ValueError(str(exc)) from exc
    if a.definition is None or len(a.definition.inputs) != 1 or len(a.definition.outputs) != 1:
        raise ValueError("Projects are exported for graphs with exactly one input and one output")
    in_type = a.types[(GRAPH_IN, a.definition.inputs[0].name)]
    out_type = a.types[a.output_sources[a.definition.outputs[0].name].key]
    in_shape = [a.env.concrete(d) for d in in_type.shape]
    out_shape = [a.env.concrete(d) for d in out_type.shape]
    try:
        _check_graph(a)
        trainable, why_not = True, ""
    except GraphTrainingError as exc:  # the model and self-test are still exported
        trainable, why_not = False, str(exc)
    if trainable and in_type.dtype in INTEGRAL:  # the exported data.py reads tables and images, not text
        trainable, why_not = False, "token-id inputs read text through a tokenizer, which the exported loop does not do"
    if None in in_shape or None in out_shape:
        raise ValueError("Give every symbol an example value so the exported self-test can build inputs")
    recipe = {**default_recipe(), **{k: v for k, v in (overrides or {}).items() if k in RECIPE_FIELDS}}
    pkg = package_name(package.name)
    digest = content_hash(package)
    recipe.update(
        {
            "input_shape": in_shape,
            "input_dtype": in_type.dtype,
            "output_shape": out_shape,
            "parameters": sum(a.param_counts.values()),
        }
    )
    objective = None
    if trainable and OBJECTIVE_SUBMODEL in package.submodels:
        problem: GraphTrainingError | None = None
        for task in [recipe["task"]] if recipe["task"] != "auto" else ["classification", "regression"]:
            try:
                objective = _load_objective(package, task)
                break
            except GraphTrainingError as exc:
                problem = exc
        if objective is None:
            raise ValueError(f"The objective graph cannot be exported: {problem}")
    loss = Template(OBJECTIVE_LOSS).substitute(rank=objective.target_rank) if objective else DEFAULT_LOSS

    def template(name: str, **values: str) -> str:
        return Template((TEMPLATES / name).read_text()).substitute(package=pkg, **values)

    files: dict[str, str] = {
        "pyproject.toml": "\n".join(
            [
                "[project]",
                f'name = "{pkg.replace("_", "-")}"',
                'version = "0.1.0"',
                f'description = "{package.name}, exported from the platform\'s Model Studio"',
                'requires-python = ">=3.10"',
                f'dependencies = ["torch=={_torch_pin()}", "numpy", "pandas", "pillow"]',
                "",
                "[project.optional-dependencies]",
                'test = ["pytest"]',
                "",
                "[build-system]",
                'requires = ["setuptools>=68"]',
                'build-backend = "setuptools.build_meta"',
                "",
                "[tool.setuptools.packages.find]",
                'where = ["src"]',
                "",
            ]
        ),
        "README.md": _readme(package.name, pkg, digest, objective is not None, why_not),
        "mgir/package.json": json.dumps(package.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        "mgir/codemap.json": json.dumps(generated["code_map"], indent=2, sort_keys=True) + "\n",
        "configs/recipe.json": json.dumps(recipe, indent=2) + "\n",
        f"src/{pkg}/__init__.py": f'"""{package.name}: generated model and training loop."""\n\n'
        'from .model import build_model\n\n__all__ = ["build_model"]\n',
        f"src/{pkg}/model.py": generated["files"]["model.py"],
        "tests/test_model.py": template("test_model.py.tmpl"),
    }
    if trainable:
        files[f"src/{pkg}/data.py"] = (TEMPLATES / "data.py.tmpl").read_text()
        files[f"src/{pkg}/train.py"] = template("train.py.tmpl", loss_factory=loss)
    if objective is not None:
        files[f"src/{pkg}/objective.py"] = objective.source
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, text in sorted(files.items()):
            zf.writestr(f"{pkg}/{path}", text)
    logger.info("Exported %s (%s) as a project of %d files", package.name, digest[:19], len(files))
    return f"{pkg}.zip", buffer.getvalue()


def _readme(name: str, pkg: str, digest: str, has_objective: bool, why_not: str) -> str:
    loss = (
        "the graph's objective (`objective.py`)"
        if has_objective
        else "cross-entropy for classification, MSE for regression"
    )
    train = (
        TRAIN_SECTION.format(pkg=pkg, loss=loss)
        if not why_not
        else f"## Training\n\nNo training loop is included: {why_not}. `build_model()` returns a standard "
        "`nn.Module` for your own loop.\n"
    )
    return f"""# {name}

Exported from Model Studio: revision `{digest}`, generator {GENERATOR_VERSION}. Nothing here imports the platform.

## Install and check

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest
```

`pytest` builds the model, checks its output shape at the example sizes and its parameter count, and runs one
training step.

{train}
## Files

| Path | What it is |
|---|---|
| `src/{pkg}/model.py` | The generated `nn.Module`; `build_model()` returns it |
| `src/{pkg}/train.py`, `data.py` | Plain PyTorch training loop and data loading (graphs the platform can train) |
| `configs/recipe.json` | Training settings and the example input/output shapes |
| `mgir/package.json` | The graph itself (MGIR), to import it back into Model Studio |
| `mgir/codemap.json` | Node id to line ranges in `model.py` |

Edits to `model.py` are not synced back to the graph.
"""
