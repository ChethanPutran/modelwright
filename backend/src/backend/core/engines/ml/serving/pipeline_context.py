"""What goes into the image of a model assembled from components: the runtime, and the module of each component the
server runs.

Which code that is comes from this process's component registry, by the names in the model's ``pipeline.json``: the
folder of a model can be written by whoever uploads one, so nothing it says is imported or copied.
"""

from __future__ import annotations

import ast
import json
import sys
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

from backend.core.engines.ml import components
from backend.core.engines.ml.runtime import parts, pipeline_runtime, values

RUNTIME = "backend.core.engines.ml.runtime"
_SHIPPED = (parts, values, pipeline_runtime)
_ALLOWED = {f"{RUNTIME}.parts", f"{RUNTIME}.values"}


class PipelineContextError(ValueError):
    pass


def _spec(described: dict[str, Any], kind: components.ComponentKind) -> components.ComponentSpec:
    name = str(described.get("name"))
    if name not in components.COMPONENTS or components.COMPONENTS.get(name).kind != kind:
        raise PipelineContextError(
            f"Serving this model needs the {kind} component {name!r}: install or enable the plugin that brings it"
        )
    return components.COMPONENTS.get(name)


def _source_of(module: str) -> Path:
    """The file of a component's module, refused when it needs code the image will not have."""
    found = import_module(module)
    path = Path(str(found.__file__))
    top = module.partition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # A single-file plugin holds register() beside its classes; the server never calls it, so what it imports is not needed.
    tree.body = [s for s in tree.body if not (isinstance(s, ast.FunctionDef) and s.name == "register")]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            wanted = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            wanted = ["." * node.level + (node.module or "")]
        else:
            continue
        for name in wanted:
            own = name.startswith(".") or name.partition(".")[0] in (top, "backend")
            if own and name not in _ALLOWED:
                raise PipelineContextError(
                    f"{module} cannot be served: it imports {name}. The module of a served component imports only "
                    f"installed libraries and {RUNTIME}.parts / .values"
                )
    return path


def _put(root: Path, module: str, source: Path) -> None:
    """``source`` written where ``module`` imports from, with empty packages above it."""
    *packages, leaf = module.split(".")
    folder = root
    for package in packages:
        folder /= package
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "__init__.py").exists():
            (folder / "__init__.py").write_text("", encoding="utf-8")
    (folder / f"{leaf}.py").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")


def write_code(model_dir: Path, context_dir: Path) -> str:
    """Write ``code/`` and ``components.json`` into the build context; returns the extra packages to install."""
    described = json.loads((model_dir / pipeline_runtime.PIPELINE_FILE).read_text(encoding="utf-8"))
    preprocess = [_spec(c, "preprocess") for c in described["preprocess"]]
    model = _spec(described["model"], "model")
    decode = _spec(described["decode"], "decode") if described.get("decode") else None
    used = [*preprocess, model, *([decode] if decode else [])]
    code = context_dir / "code"
    for shipped in _SHIPPED:
        _put(code, shipped.__name__, Path(str(shipped.__file__)))
    for module in sorted({spec.entry.partition(":")[0] for spec in used}):
        if module in sys.stdlib_module_names or module in {s.__name__ for s in _SHIPPED}:
            continue
        _put(code, module, _source_of(module))
    (context_dir / "components.json").write_text(
        json.dumps(
            {
                "preprocess": [s.entry for s in preprocess],
                "model": model.entry,
                "decode": decode.entry if decode else None,
            }
        ),
        encoding="utf-8",
    )
    try:
        wanted = sorted({r for spec in used for r in spec.requirements})
        return "".join(f" {name}=={metadata.version(name)}" for name in wanted)
    except metadata.PackageNotFoundError as exc:
        raise PipelineContextError(f"Serving this model needs the package {exc.name}, which is not installed") from exc
