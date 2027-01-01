"""The server of a model assembled from components: the build context is run as the image would run it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from backend.core.engines.ml.components import COMPONENTS, ComponentSpec
from backend.core.engines.ml.serving.deploy import DeploymentError, build_context, usage
from backend.core.engines.ml.training.assembled import Choice, train_assembled

from .points_components import Points, write_points
from .test_assembled import _assembly, _params

# Runs in its own process with the build context first on the path, so ``backend`` is what the image would hold.
_CLIENT = """
import json, os, sys
sys.path.insert(0, os.getcwd())
from fastapi.testclient import TestClient
import server
client = TestClient(server.app)
out = {"info": client.get("/info").json(), "answers": []}
for body in json.loads(sys.argv[1]):
    reply = client.post("/predict", json=body)
    out["answers"].append([reply.status_code, reply.json()])
out["outside"] = sorted(
    m.__name__ for n, m in sys.modules.items() if n.split(".")[0] == "backend" and not m.__file__.startswith(os.getcwd())
)
print(json.dumps(out))
"""


@pytest.fixture(autouse=True)
def parts() -> Iterator[None]:
    module = Points.__module__
    names = {
        "points": ("source", "Points"),
        "centre": ("preprocess", "Scale"),
        "two_layers": ("model", "Classifier"),
        "verdict": ("decode", "Verdict"),
    }
    for name, (kind, cls) in names.items():
        COMPONENTS.register(name, ComponentSpec(name, kind, name, f"{module}:{cls}"))  # type: ignore[arg-type]
    yield
    for name in names:
        COMPONENTS.unregister(name)


def _serve(context: Path, bodies: list[dict[str, Any]]) -> dict[str, Any]:
    env = {**os.environ, "MODEL_DIR": str(context / "model")}
    env.pop("PYTHONPATH", None)
    done = subprocess.run(
        [sys.executable, "-c", _CLIENT, json.dumps(bodies)],
        cwd=context,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.splitlines()[-1])


def _trained(tmp_path: Path, **changes: Any) -> Path:
    out = tmp_path / "model"
    train_assembled(_assembly(**changes), _params(write_points(tmp_path / "points.txt"), out, num_epochs=30))
    return out


def test_the_built_context_serves_predictions_without_the_platform(tmp_path: Path) -> None:
    context = build_context(str(_trained(tmp_path)), tmp_path / "context")

    result = _serve(
        context,
        [
            {"records": [{"x": [0.0, 0.0]}, {"x": [0.9, 0.8]}], "top_k": 1},
            {"records": [{"x": [0.1, 0.2, 0.3]}]},
            {"records": [{"y": 1}]},
        ],
    )

    assert [f["field"] for f in result["info"]["fields"]] == ["x"]
    assert result["info"]["classes"] == ["low", "high"]
    (status, good), (shape_status, shape), (missing_status, missing) = result["answers"]
    assert status == 200, good
    assert [answer[0]["class"] for answer in good["predictions"]] == ["low", "high"]
    assert shape_status == 400 and "record 1: x: shape [3]" in shape["detail"]
    assert missing_status == 400 and "x is missing" in missing["detail"]
    assert result["outside"] == []
    # Only what a request runs is copied: not the platform's losses or metrics.
    assert not (context / "code" / "backend" / "core" / "engines" / "ml" / "losses.py").exists()


def test_a_decode_component_writes_the_answer(tmp_path: Path) -> None:
    context = build_context(str(_trained(tmp_path, decode=Choice("verdict"))), tmp_path / "context")

    [[status, body]] = _serve(context, [{"records": [{"x": [0.9, 0.8]}]}])["answers"]

    assert (status, body) == (200, {"predictions": ["high"]})


def test_the_code_served_comes_from_the_registry_not_from_the_model(tmp_path: Path) -> None:
    model = _trained(tmp_path)
    described = json.loads((model / "pipeline.json").read_text())
    described["model"]["name"] = "os:system"
    (model / "pipeline.json").write_text(json.dumps(described))

    with pytest.raises(DeploymentError, match="install or enable the plugin"):
        build_context(str(model), tmp_path / "context")


def test_a_component_that_needs_the_platform_is_refused(tmp_path: Path) -> None:
    model = _trained(tmp_path)
    COMPONENTS.unregister("two_layers")
    COMPONENTS.register(
        "two_layers",
        ComponentSpec("two_layers", "model", "c", "backend.core.engines.ml.training.assembled:AssembledProgram"),
    )

    with pytest.raises(DeploymentError, match="cannot be served: it imports backend"):
        build_context(str(model), tmp_path / "context")


def test_usage_shows_a_predict_request(tmp_path: Path) -> None:
    examples = usage("http://host", str(_trained(tmp_path)))

    assert "/predict" in examples["predict"] and '"x"' in examples["predict"]
