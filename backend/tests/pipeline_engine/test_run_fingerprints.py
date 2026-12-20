"""D22 §5: a run records what configured it, and each step records a config hash and a fingerprint."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from backend.common.enums import JobPriority, NodeType
from backend.core.engines.runs.models import Pipeline, PipelineNode
from backend.core.pipeline.engine import fingerprints
from backend.core.pipeline.engine.orchestrator import ExecutionContext, PipelineOrchestrator
from backend.core.pipeline.engine.run_insights import run_detail

HASHES = {"dataset_path": {"kind": "data", "path": "var/data/a", "sha256": "a" * 64}}


def test_config_hash_ignores_key_order_and_credentials() -> None:
    a = fingerprints.config_hash({"lr": 0.1, "epochs": 2, "api_key": "one"})
    b = fingerprints.config_hash({"epochs": 2, "api_key": "two", "lr": 0.1})
    assert a == b
    assert a != fingerprints.config_hash({"lr": 0.2, "epochs": 2, "api_key": "one"})
    nested = fingerprints.config_hash({"auth": {"token": "x", "user": "u"}})
    assert nested == fingerprints.config_hash({"auth": {"token": "y", "user": "u"}})
    assert nested != fingerprints.config_hash({"auth": {"token": "x", "user": "v"}})


def test_a_fingerprint_follows_config_inputs_and_code() -> None:
    cfg = fingerprints.config_hash({"lr": 0.1})
    base = fingerprints.step_fingerprint("training", cfg, HASHES, True, "abc")
    assert base == fingerprints.step_fingerprint("training", cfg, HASHES, True, "abc")
    assert base != fingerprints.step_fingerprint("training", fingerprints.config_hash({"lr": 0.2}), HASHES, True, "abc")
    other = {"dataset_path": {**HASHES["dataset_path"], "sha256": "b" * 64}}
    assert base != fingerprints.step_fingerprint("training", cfg, other, True, "abc")
    assert base != fingerprints.step_fingerprint("training", cfg, HASHES, True, "def")
    assert base != fingerprints.step_fingerprint("evaluation", cfg, HASHES, True, "abc")


def test_a_fingerprint_is_unknown_until_the_inputs_are_hashed_but_a_source_has_one() -> None:
    cfg = fingerprints.config_hash({})
    assert fingerprints.step_fingerprint("training", cfg, None, True, "abc") is None
    assert fingerprints.step_fingerprint("training", cfg, {"x": {"path": "p"}}, True, "abc") is None
    assert fingerprints.step_fingerprint("data_collection", cfg, None, False, "abc") is not None


def _orchestrator() -> PipelineOrchestrator:
    return PipelineOrchestrator.__new__(PipelineOrchestrator)


def test_step_summary_carries_the_hashes() -> None:
    node = PipelineNode(name="Train", type=NodeType.MODEL_TRAINING)
    node.config.parameters = {"num_epochs": 2}
    ctx = SimpleNamespace(
        execution_id=uuid4(),
        pipeline=SimpleNamespace(get_dependencies=lambda _id: ["prep"]),
        environment={"code_version": "abc"},
    )
    view = _orchestrator()._node_summary(ctx, node)
    assert view["config_hash"] == fingerprints.config_hash({"num_epochs": 2})
    assert view["fingerprint"] is None  # has an upstream step but no input hashes yet
    node.metadata = {"output": {"input_hashes": HASHES}}
    assert _orchestrator()._node_summary(ctx, node)["fingerprint"] == fingerprints.step_fingerprint(
        node.type.value, view["config_hash"], HASHES, True, "abc"
    )


def test_the_run_entry_records_the_revisions_and_the_definition_hash() -> None:
    from datetime import UTC, datetime

    ctx = ExecutionContext(uuid4(), Pipeline(name="p"), None, JobPriority.NORMAL, datetime.now(UTC))
    ctx.definition = {
        "nodes": [{"id": "train", "name": "Train", "type": "training", "config": {"lr": 0.1}}],
        "edges": [],
    }
    ctx.origin = {
        "pipeline_revision": 3,
        "recipe": {"id": "rc_0123456789ab", "revision": 7, "requested": "latest"},
        "sweep": {"id": "sw_1", "trial": 4},
    }
    entry: dict[str, Any] = _orchestrator()._execution_entry(ctx)
    assert entry["pipeline_revision"] == 3
    assert entry["recipe_binding"] == {"id": "rc_0123456789ab", "revision": 7, "requested": "latest"}
    assert entry["sweep_trial"] == {"id": "sw_1", "trial": 4}
    assert entry["definition_hash"] == fingerprints.definition_hash(ctx.definition)
    detail = run_detail({**entry, "run_number": 5}, None, None)
    assert detail["pipeline_revision"] == 3 and detail["recipe_binding"]["revision"] == 7
    assert detail["definition_hash"] == entry["definition_hash"]


def test_a_run_without_an_origin_has_nulls() -> None:
    from datetime import UTC, datetime

    ctx = ExecutionContext(uuid4(), Pipeline(name="p"), None, JobPriority.NORMAL, datetime.now(UTC))
    entry = _orchestrator()._execution_entry(ctx)
    assert entry["pipeline_revision"] is None and entry["recipe_binding"] is None and entry["definition_hash"] is None
