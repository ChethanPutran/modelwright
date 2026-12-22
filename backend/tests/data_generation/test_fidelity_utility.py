"""D25 phase 3 in the engine: row keys, the exclusion list, the fidelity verifier and the utility evaluation (train
on synthetic, test on real)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.core.engines.data_generation import (
    GENERATOR_KINDS,
    GeneratedRecord,
    GenerationContext,
    default_document,
    generate,
    parse,
)
from backend.core.engines.data_generation.fidelity import compare
from backend.core.engines.data_generation.keys import row_key
from backend.core.engines.data_generation.records import GeneratorError
from backend.core.engines.data_generation.utility import evaluate_utility
from backend.core.engines.data_generation.verifiers.fidelity import FidelitySettings, check_fidelity


def _table(n: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(shift, 1, n)
    plan = rng.choice(["basic", "pro", "team"], n, p=[0.6, 0.3, 0.1] if not shift else [0.1, 0.3, 0.6])
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(0, 0.1, n),
            "plan": plan,
            "id": [f"u{seed}-{i}" for i in range(n)],
            "label": ((x + (plan == "pro")) > 0.3).astype(int),
        }
    )


def test_a_row_key_survives_csv_jsonl_and_parquet_round_trips(tmp_path: Path) -> None:
    rows = [
        {"age": 31, "income": 1234.5678901234, "plan": "pro", "note": None, "active": True, "code": "007"},
        {"age": 40, "income": 0.1 + 0.2, "plan": "basic", "note": "x", "active": False, "code": "12"},
    ]
    keys = [row_key(r) for r in rows]
    frame = pd.DataFrame(rows)
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame.to_json(tmp_path / "data.jsonl", orient="records", lines=True)
    frame.to_parquet(tmp_path / "data.parquet")
    for read in (
        pd.read_csv(tmp_path / "data.csv"),
        pd.read_json(tmp_path / "data.jsonl", lines=True),
        pd.read_parquet(tmp_path / "data.parquet"),
    ):
        back = [row_key({str(k): v for k, v in r.items()}) for r in read.to_dict(orient="records")]
        assert back[1] == keys[1]
    assert row_key({**rows[0], "split": "train", "is_synthetic": 1}, skip=["is_synthetic"]) == keys[0]
    assert keys[0] != keys[1]


def test_rows_on_the_exclusion_list_are_dropped_before_the_verifiers() -> None:
    document = default_document(GENERATOR_KINDS["tabular.classification"])
    first = generate(parse(document), 50, GenerationContext(seed=3))
    marked = [row_key(r.fields) for r in first.records[:4]]
    again = generate(parse({**document, "exclusions": marked}), 50, GenerationContext(seed=3))
    assert again.dropped["excluded:marked_bad"] == 4 and again.generated == 50
    assert {row_key(r.fields) for r in again.records}.isdisjoint(marked)


def test_fidelity_scores_the_same_distribution_high_and_a_shifted_one_low() -> None:
    real = _table(3000, 0)
    same = compare(real, _table(2000, 1), ["x", "y", "plan", "id", "label"], seed=0)
    shifted = compare(real, _table(2000, 2, shift=2.0), ["x", "y", "plan", "id", "label"], seed=0)
    assert same["score"] > 0.9 > 0.7 > shifted["score"]
    assert same["skipped"] == {"id": "id"}
    columns = {c["column"]: c for c in shifted["columns"]}
    assert columns["x"]["type"] == "numeric" and columns["x"]["p_value"] < 0.01
    assert columns["plan"]["type"] == "categorical" and columns["plan"]["distance"] > 0.3
    assert shifted["columns"][0]["distance"] >= shifted["columns"][-1]["distance"]  # worst first
    assert set(same["correlation"]["worst_pair"]) <= {"x", "y", "label"} and same["correlation"]["mean_abs_diff"] < 0.05
    assert same["closest"]["sampled"] == 2000 and same["closest"]["real_median"] > 0


def test_the_fidelity_verifier_drops_copies_of_real_rows() -> None:
    real = _table(500, 0).drop(columns=["id"])
    reference = real.to_dict(orient="records")
    records = [GeneratedRecord(dict(r)) for r in _table(200, 5).drop(columns=["id"]).to_dict(orient="records")]
    records += [GeneratedRecord(dict(reference[i])) for i in range(3)]  # copies
    ctx = GenerationContext(seed=0, reference_rows={"ds_real": reference})
    result = check_fidelity(records, FidelitySettings(dataset_id="ds_real"), ctx)
    assert result.dropped == {"copy_of_real": 3} and len(result.kept) == 200
    assert result.metrics["copies"] == 3 and 0 < result.metrics["score"] <= 1
    kept_copies = check_fidelity(records, FidelitySettings(dataset_id="ds_real", drop_copies=False), ctx)
    assert len(kept_copies.kept) == 203 and not kept_copies.dropped
    with pytest.raises(GeneratorError, match="not loaded"):
        check_fidelity(records, FidelitySettings(dataset_id="other"), ctx)
    with pytest.raises(GeneratorError) as missing:
        check_fidelity(records, FidelitySettings(dataset_id="ds_real", columns=["nope"]), ctx)
    assert missing.value.field == "columns"


def test_utility_trains_on_synthetic_real_and_both_and_scores_on_held_out_real_rows() -> None:
    real, synthetic = _table(1000, 0), _table(800, 1)
    result = evaluate_utility(synthetic, real, "label", skip=["id"])
    assert result["task"] == "classification" and result["test_rows"] == 300 and "id" not in result["features"]
    models = result["models"]
    assert set(models) == {"synthetic", "real", "real_plus_synthetic"}
    assert models["synthetic"]["train_rows"] == 800 and models["real_plus_synthetic"]["train_rows"] == 1500
    assert all(m["macro_f1"] > 0.8 for m in models.values())
    noise = synthetic.assign(label=np.random.default_rng(9).integers(0, 2, len(synthetic)))
    assert evaluate_utility(noise, real, "label", skip=["id"])["models"]["synthetic"]["macro_f1"] < 0.7
    regression = evaluate_utility(synthetic, real, "y", skip=["id", "label"])
    assert regression["task"] == "regression" and regression["models"]["synthetic"]["r2"] > 0.9


def test_utility_handles_text_and_names_the_field_of_a_bad_request() -> None:
    rng = np.random.default_rng(0)
    words = {"pos": "great lovely excellent fast", "neg": "awful broken slow terrible"}
    labels = rng.choice(["pos", "neg"], 300)
    texts = [
        f"the {rng.choice(['phone', 'laptop'])} I bought was {words[label]} overall, would say so" for label in labels
    ]
    frame = pd.DataFrame({"text": texts, "label": labels})
    result = evaluate_utility(frame.iloc[:150], frame.iloc[150:], "label")
    assert result["models"]["synthetic"]["accuracy"] > 0.9
    with pytest.raises(GeneratorError) as missing:
        evaluate_utility(frame, frame.drop(columns=["label"]), "label")
    assert missing.value.field == "target"
    with pytest.raises(GeneratorError) as few:
        evaluate_utility(frame, frame.iloc[:20], "label")
    assert few.value.field == "test_share"
